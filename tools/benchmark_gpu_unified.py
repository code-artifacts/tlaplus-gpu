#!/usr/bin/env python3
"""Compare frozen pre-merge backends with CPU and unified in fresh JVMs."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import time


REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "dist/gpu-unified-baseline-20261021"
MODELS = {
    "CoffeeCan": ("CoffeeCan", "CoffeeCan3000Beans.cfg", 16777216),
    "Dijkstra": ("MC", "MC.cfg", 1048576),
    "KVStore": ("MCKVsnap", "MCKVsnap.cfg", 134217728),
}
MODES = ("cpu", "host", "gpu", "unified-before", "unified")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_probe():
    result = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "1")}
    try:
        cuda = ctypes.CDLL("/usr/local/cuda-12.4/lib64/libcudart.so")
        count = ctypes.c_int()
        status = cuda.cudaGetDeviceCount(ctypes.byref(count))
        result.update(cuda_status=status, device_count=count.value)
        result["available"] = status == 0 and count.value > 0
    except OSError as error:
        result.update(available=False, error=str(error))
    try:
        probe = subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True, timeout=15)
        result["nvidia_smi"] = probe.stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        result["nvidia_smi"] = str(error)
    return result


def artifacts(args, mode):
    if mode in ("cpu", "host", "gpu"):
        library = args.old_root
        jar = library / "tlatools/org.lamport.tlatools/dist/tla2tools.jar"
    elif mode == "unified-before":
        library = args.before_root
        jar = library / "tla2tools.jar"
    else:
        library = REPO
        jar = REPO / "tlatools/org.lamport.tlatools/dist/tla2tools.jar"
    native = None if mode == "cpu" else library / (
        "libtlc_gpu_checked_host.so" if mode == "host" else "libtlc_gpu_checked_semantic.so")
    return jar, library, native


def command(args, model, mode, directory):
    name, config, original_hash = MODELS[model]
    folder = REPO / "experiment/simple" / model
    jar, library, _ = artifacts(args, mode)
    options = ["-Xms4g", "-Xmx160g", "-XX:+UseParallelGC",
               "-Djava.library.path=" + str(library)]
    if mode == "cpu":
        options.append("-Dtlc2.TLCGlobals.useGPU=false")
    else:
        compact = args.resources == "compact"
        # The resource experiment is separate; within it every GPU backend agrees.
        capacity = (16777216 if model == "CoffeeCan" else 1048576) if compact else original_hash
        settings = {
            "tlc2.TLCGlobals.useGPU": "true", "tlc.gpu.generic.force": "true",
            "tlc.gpu.generic.execution.profile": "checked-auto",
            "tlc.gpu.checked.semantic.backend": mode if mode in ("host", "gpu") else "unified",
            "tlc.gpu.generic.execution.report": "true",
            "tlc.gpu.generic.frontier": "gpu-segmented",
            "tlc.gpu.generic.drain": "false", "tlc.gpu.generic.gc.enabled": "false",
            "tlc.gpu.generic.batch.states": 65536,
            "tlc.gpu.generic.frontier.segment.max.states": 131072,
            "tlc.gpu.generic.gpu.segment.accepted.max.states": 262144 if compact else 4194304,
            "tlc.gpu.generic.gpu.segment.output.max.states": 131072,
            "tlc.gpu.generic.gpu.segment.output.heap.words": 4194304 if compact else 8388608,
            "tlc.gpu.generic.gpu.segment.share.capacity": 262144 if compact else 1048576,
            "tlc.gpu.generic.stack.bytes": 65536,
            "tlc.gpu.generic.max.states": 131072,
            "tlc.gpu.generic.hash.capacity": capacity,
            "tlc.gpu.generic.heap.extra.words": 33554432 if compact else 268435456,
            "tlc.gpu.checked.edge.max.states": 4194304,
            "tlc.gpu.checked.live.direct": "true",
            "tlc.gpu.checked.live.direct.max.bytes": 8589934592,
            "tlc.gpu.checked.live.gpu.trim": "true",
        }
        if args.timings:
            settings["tlc.gpu.checked.performance.report"] = "true"
        if args.validate_layers:
            settings.update({"tlc.validation.dump.dir": directory / "layers",
                             "tlc.validation.dump.format": "fingerprints",
                             "tlc.validation.mode": mode})
        options.extend("-D{}={}".format(key, value) for key, value in settings.items())
    if args.validate_layers and mode == "cpu":
        options.extend(["-Dtlc.validation.dump.dir=" + str(directory / "layers"),
                        "-Dtlc.validation.dump.format=fingerprints", "-Dtlc.validation.mode=cpu"])
    return [str(args.java)] + options + [
        "-jar", str(jar), "-deadlock", "-workers", "1", "-fp", "80",
        "-seed", "-4330492216481199137", "-checkpoint", "0",
        "-metadir", str(directory / "states"), "-config", str(folder / config),
        "-modelcheck", str(folder / (name + ".tla"))]


def parse_log(log, mode, returncode):
    result = {"status": "failed"}
    counts = re.findall(r"([\d,]+) states generated, ([\d,]+) distinct states found, ([\d,]+) states left on queue", log)
    if counts:
        result.update(zip(("generated", "distinct", "queue"),
                          (int(value.replace(",", "")) for value in counts[-1])))
    depth = re.findall(r"depth of the complete state graph search is (\d+)", log)
    if depth:
        result["depth"] = int(depth[-1])
    live = re.findall(r"GPU CSR direct liveness: .*seconds=([\d.]+)", log)
    if live:
        result["liveness_seconds"] = float(live[-1])
    result["placement"] = next((line for line in log.splitlines()
                                if line.startswith("GPU semantic backend:")), "")
    expected = {"host": "CHECKED_AUTO", "gpu": "CHECKED_AUTO_GPU_SEMANTIC",
                "unified": "CHECKED_AUTO_UNIFIED", "unified-before": "CHECKED_AUTO_UNIFIED"}
    backends = re.findall(r"GPU progress: backend=([^,\s]+)", log)
    backend_ok = (not backends) if mode == "cpu" else bool(backends) and set(backends) == {expected[mode]}
    complete = (returncode == 0 and "Model checking completed. No error has been found." in log
                and "Finished in " in log and result.get("queue") == 0)
    if complete and backend_ok:
        result["status"] = "completed"
    elif complete:
        result["status"] = "wrong-backend"
    elif "java.net.SocketException: Operation not permitted" in log:
        result["status"] = "environment-blocked"
        result["reason"] = "TLC FPSet local RMI listener is prohibited by this sandbox"
    return result


def run_one(args, model, mode, repeat, probe):
    directory = args.output / model / mode / ("run-{:02d}".format(repeat))
    directory.mkdir(parents=True, exist_ok=False)
    argv = command(args, model, mode, directory)
    jar, library, native = artifacts(args, mode)
    inputs = [jar] + ([native] if native else [])
    inputs += sorted(path for path in (REPO / "experiment/simple" / model).rglob("*")
                     if path.suffix in (".tla", ".cfg") and path.is_file())
    environment = os.environ.copy()
    # Implicit JVM options could silently change one of the checked responsibilities.
    for key in ("JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS", "_JAVA_OPTIONS", "CLASSPATH"):
        environment.pop(key, None)
    environment["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.4/lib64:{}:{}".format(
        library, environment.get("LD_LIBRARY_PATH", ""))
    metadata = {"argv": argv, "cwd": str(REPO / "experiment/simple" / model),
                "environment": {key: environment[key] for key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")},
                "artifacts": {str(path): sha256(path) if path.is_file() else "MISSING" for path in inputs}}
    (directory / "command.json").write_text(json.dumps(metadata, indent=2) + "\n")
    shell = "cd {}\n{} {}\n".format(shlex.quote(metadata["cwd"]),
        " ".join("{}={}".format(key, shlex.quote(value)) for key, value in metadata["environment"].items()),
        " ".join(shlex.quote(part) for part in argv))
    (directory / "command.sh").write_text(shell)
    record = {"model": model, "mode": mode, "repeat": repeat, "resources": args.resources}
    if any(value == "MISSING" for value in metadata["artifacts"].values()):
        record["status"] = "missing-artifact"
    elif mode != "cpu" and not probe["available"]:
        record["status"] = "gpu-unavailable"
        (directory / "run.log").write_text("GPU preflight failed; TLC was not started. See gpu-probe.json.\n")
    else:
        print("Running {} {} #{}".format(model, mode, repeat), flush=True)
        started = time.monotonic()
        measured_argv = argv
        if Path("/usr/bin/time").is_file():
            measured_argv = ["/usr/bin/time", "-f",
                             '{"user_seconds":%U,"system_seconds":%S,"peak_rss_kib":%M}',
                             "-o", str(directory / "usage.json")] + argv
        with (directory / "run.log").open("w") as output:
            child = subprocess.Popen(measured_argv, cwd=metadata["cwd"], env=environment,
                                     stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = child.wait(timeout=args.timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                if isinstance(error, KeyboardInterrupt):
                    raise
                code = 124
        record["wall_seconds"] = time.monotonic() - started
        record["returncode"] = code
        try:
            record.update(json.loads((directory / "usage.json").read_text()))
        except (OSError, ValueError):
            pass
        record.update(parse_log((directory / "run.log").read_text(errors="replace"), mode, code))
        if code == 124:
            record["status"] = "timeout"
    (directory / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print("{} {} #{}: {}".format(model, mode, repeat, record["status"]), flush=True)
    return record


def summarize(records, output):
    lines = ["model\tmode\tcompleted/runs\tmedian_wall_seconds\tstatus"]
    for model, mode in dict.fromkeys((r["model"], r["mode"]) for r in records):
        group = [r for r in records if (r["model"], r["mode"]) == (model, mode)]
        completed = [r for r in group if r["status"] == "completed"]
        same_counts = len({(r.get("generated"), r.get("distinct"), r.get("depth")) for r in completed}) <= 1
        status = ",".join(sorted({r["status"] for r in group})) if same_counts else "inconsistent-counts"
        seconds = "{:.3f}".format(statistics.median(r["wall_seconds"] for r in completed)) if completed else ""
        lines.append("{}\t{}\t{}/{}\t{}\t{}".format(model, mode, len(completed), len(group), seconds, status))
    text = "\n".join(lines) + "\n"
    (output / "summary.tsv").write_text(text)
    (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    agreements = {}
    for model in dict.fromkeys(r["model"] for r in records):
        completed = [r for r in records if r["model"] == model and r["status"] == "completed"]
        agreements[model] = {
            "completed_modes": sorted({r["mode"] for r in completed}),
            "all_requested_completed": all(r["status"] == "completed" for r in records if r["model"] == model),
            "same_final_counts": len({(r.get("generated"), r.get("distinct"), r.get("depth"))
                                      for r in completed}) == 1 if completed else None,
            "note": "Final counts alone do not prove equal reachable-state sets; use --validate-layers separately.",
        }
    (output / "agreement.json").write_text(json.dumps(agreements, indent=2) + "\n")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old-root", type=Path, default=BASELINE / "old")
    parser.add_argument("--before-root", type=Path, default=BASELINE / "unified-before")
    parser.add_argument("--java", type=Path, default=Path("/usr/local/jdk/jdk-12/bin/java"))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--resources", choices=("original", "compact"), default="original")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--timings", action="store_true")
    parser.add_argument("--validate-layers", action="store_true", help="correctness run, excluded from timing comparisons")
    args = parser.parse_args()
    models, modes = args.models.split(","), args.modes.split(",")
    if not set(models) <= set(MODELS) or not set(modes) <= set(MODES) or args.repeats < 1 or args.timeout < 1:
        parser.error("invalid models, modes, repeats or timeout")
    args.output = args.output.resolve()
    args.old_root, args.before_root = args.old_root.resolve(), args.before_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    probe = gpu_probe()
    (args.output / "gpu-probe.json").write_text(json.dumps(probe, indent=2) + "\n")
    (args.output / "settings.json").write_text(json.dumps({
        "models": models, "modes": modes, "repeats": args.repeats, "resources": args.resources,
        "timeout": args.timeout, "validation_layers": args.validate_layers,
        "timings": args.timings, "java": str(args.java),
        "jvm": ["-Xms4g", "-Xmx160g", "-XX:+UseParallelGC"],
        "tlc": ["-deadlock", "-workers 1", "-fp 80", "-seed -4330492216481199137", "-checkpoint 0"],
    }, indent=2) + "\n")
    records = []
    for model in models:
        for repeat in range(1, args.repeats + 1):
            shift = (repeat - 1) % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                records.append(run_one(args, model, mode, repeat, probe))
                summarize(records, args.output)
    completed = [r for r in records if r["status"] == "completed"]
    consistent = all(len({(r.get("generated"), r.get("distinct"), r.get("depth"))
                         for r in completed if r["model"] == model}) <= 1 for model in models)
    return 0 if consistent and len(completed) == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
