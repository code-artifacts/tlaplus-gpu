#!/usr/bin/env python3
"""Capture immutable inputs and compare checked GPU runs without claiming full equivalence."""

import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
JAR = Path("tlatools/org.lamport.tlatools/dist/tla2tools.jar")
GPU_SOURCE = Path("tlatools/org.lamport.tlatools/src/tlc2/tool/gpu")
BACKENDS = {
    "cpu": None, "host": "CHECKED_AUTO", "safety-baseline": "CHECKED_AUTO_SAFETY_GPU",
    "safety-hot": "CHECKED_AUTO_SAFETY_GPU", "safety-tasks": "CHECKED_AUTO_SAFETY_GPU",
    "safety-optimized": "CHECKED_AUTO_SAFETY_GPU", "safety-typeplan": "CHECKED_AUTO_SAFETY_GPU",
    "safety-nextmemo": "CHECKED_AUTO_SAFETY_GPU", "safety-memo": "CHECKED_AUTO_SAFETY_GPU",
    "safety-action-domains": "CHECKED_AUTO_SAFETY_GPU", "safety-action-grouped": "CHECKED_AUTO_SAFETY_GPU",
    "safety-collections": "CHECKED_AUTO_SAFETY_GPU", "safety-candidates": "CHECKED_AUTO_SAFETY_GPU",
    "safety-pipeline": "CHECKED_AUTO_SAFETY_GPU",
    "safety-compute-baseline": "CHECKED_AUTO_SAFETY_GPU",
    "safety-compute-profile": "CHECKED_AUTO_SAFETY_GPU",
    "safety-prepared": "CHECKED_AUTO_SAFETY_GPU",
    "capability-auto": None,
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n")


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO)] + list(args),
                                   universal_newlines=True).strip()


def snapshot(output, model, config, copy_artifacts=False):
    output.mkdir(parents=True, exist_ok=False)
    artifacts = [JAR] + [p.relative_to(REPO) for p in sorted(REPO.glob("libtlc_gpu*.so"))]
    sources = list((REPO / GPU_SOURCE).glob("*.java")) + list((REPO / GPU_SOURCE).glob("*.cu"))
    sources += list((REPO / GPU_SOURCE).glob("*.h"))
    sources += [REPO / "tlatools/org.lamport.tlatools/src/tlc2/tool/ModelChecker.java"]
    specs = sorted(p for p in (set(model.parent.rglob("*.tla")) | set(model.parent.rglob("*.cfg")))
                   if "_TTrace_" not in p.name)
    manifest = {
        "created_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        "git_head": git("rev-parse", "HEAD"), "git_status": git("status", "--short"),
        "artifacts": {str(p): digest(REPO / p) for p in artifacts},
        "sources": {str(p.relative_to(REPO)): digest(p) for p in sorted(sources)},
        "specifications": {str(p): digest(p) for p in specs},
        "model": str(model), "config": str(config), "config_sha256": digest(config),
        "model_sha256": digest(model), "fp": 80, "seed": -4330492216481199137,
        "validation_limit": "fingerprint layers are not full state-set equivalence",
    }
    write_json(output / "baseline.json", manifest)
    (output / "source.diff").write_text(git("diff", "--", str(GPU_SOURCE), "tools",
        "tlatools/org.lamport.tlatools/src/tlc2/tool/ModelChecker.java"))
    if copy_artifacts:
        for p in artifacts:
            target = output / "artifacts" / p
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(REPO / p), str(target))
        source_dir = output / "sources"
        for p in sources:
            target = source_dir / p.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(p), str(target))
        for index, p in enumerate(specs):
            target = output / "specifications" / (str(index) + "-" + p.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(p), str(target))
    return manifest


def command(args, directory):
    backend = args.backend
    env = os.environ.copy()
    for key in ("_JAVA_OPTIONS", "JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS"):
        env.pop(key, None)
    # Baselines must not inherit optimization or diagnostic switches from the shell.
    for key in ("HOT_IR", "ACTION_TASKS", "PROFILE", "DIAGNOSTICS", "TIMELINE",
                "INVARIANT_PLAN", "NEXT_MEMO", "SEGMENT_REPORT", "ACTION_DOMAINS", "ACTION_GROUPED", "COLLECTION_IR",
                "LAYER_PROGRESS", "FILTER_INDEX", "SELECTIVE_CANDIDATES", "PINNED_PAGE_POOL", "CACHE_ADAPTIVE",
                "FAILURE_CAPTURE", "IR_MAP", "CANONICAL_PIPELINE", "SPLIT_CHECKS"):
        env["TLC_GPU_SAFETY_" + key] = "0"
    env["TLC_GPU_SAFETY_CANDIDATE_LANES"] = "1"
    env["TLC_GPU_SAFETY_COMPUTE_MODE"] = "off"
    env.pop("TLC_GPU_SAFETY_PREPARED_ACTIONS", None)
    env.pop("TLC_GPU_SAFETY_SAMPLE_EVERY", None)
    compute_backends = ("safety-compute-baseline", "safety-compute-profile", "safety-prepared")
    action_backends = ("safety-action-domains", "safety-action-grouped", "safety-collections", "safety-candidates", "safety-pipeline") + compute_backends
    memo_backends = ("safety-typeplan", "safety-nextmemo", "safety-memo") + action_backends
    env["TLC_GPU_SAFETY_HOT_IR"] = "1" if backend in ("safety-hot", "safety-optimized") + memo_backends else "0"
    env["TLC_GPU_SAFETY_ACTION_TASKS"] = "1" if backend in ("safety-tasks", "safety-optimized") + memo_backends else "0"
    env["TLC_GPU_SAFETY_INVARIANT_PLAN"] = "1" if backend in ("safety-typeplan", "safety-memo") + action_backends else "0"
    env["TLC_GPU_SAFETY_NEXT_MEMO"] = "1" if backend in ("safety-nextmemo", "safety-memo") + action_backends else "0"
    env["TLC_GPU_SAFETY_ACTION_DOMAINS"] = "1" if backend in action_backends else "0"
    env["TLC_GPU_SAFETY_ACTION_GROUPED"] = "1" if backend in action_backends[1:] else "0"
    env["TLC_GPU_SAFETY_COLLECTION_IR"] = "1" if backend in ("safety-collections", "safety-candidates", "safety-pipeline") + compute_backends else "0"
    env["TLC_GPU_SAFETY_CANDIDATE_LANES"] = "4" if backend in ("safety-candidates", "safety-pipeline") else "1"
    for key in ("FILTER_INDEX", "SELECTIVE_CANDIDATES", "PINNED_PAGE_POOL", "CACHE_ADAPTIVE"):
        env["TLC_GPU_SAFETY_" + key] = "1" if backend in ("safety-pipeline",) + compute_backends else "0"
    if backend in ("safety-compute-profile", "safety-prepared"):
        env["TLC_GPU_SAFETY_COMPUTE_MODE"] = "prepared" if backend == "safety-prepared" else "profile"
        interval = getattr(args, "sample_every", 128)
        if interval not in (0,) + tuple(1 << i for i in range(17)) or (interval == 0 and backend != "safety-prepared"):
            raise ValueError("sample interval must be a power of two in 1..65536; only prepared permits 0")
        env["TLC_GPU_SAFETY_SAMPLE_EVERY"] = str(interval)
    if backend == "safety-prepared":
        env["TLC_GPU_SAFETY_CANONICAL_PIPELINE"] = "1"
        env["TLC_GPU_SAFETY_SPLIT_CHECKS"] = "1"
        actions = getattr(args, "prepared_actions", None)
        if not actions or not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", actions):
            raise ValueError("safety-prepared requires --prepared-actions with measured zero-based branch IDs")
        env["TLC_GPU_SAFETY_PREPARED_ACTIONS"] = ",".join(map(str, sorted(set(map(int, actions.split(","))))))
    if args.profile:
        env["TLC_GPU_SAFETY_PROFILE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = args.device
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.4/lib64:" + str(REPO) + ":" + env.get("LD_LIBRARY_PATH", "")
    opts = ["-Xms2g", "-Xmx16g", "-XX:+UseParallelGC", "-Djava.library.path=" + str(REPO)]
    if args.kind == "verify":
        opts += ["-Dtlc.validation.dump.dir=" + str(directory / "layers"),
                 "-Dtlc.validation.dump.format=fingerprints", "-Dtlc.validation.mode=" + backend]
    if backend == "cpu":
        opts += ["-Dtlc2.TLCGlobals.useGPU=false"]
    else:
        opts += ["-Dtlc2.TLCGlobals.useGPU=true", "-Dtlc.gpu.generic.force=true",
                 "-Dtlc.gpu.generic.execution.profile=" + ("capability-auto" if backend == "capability-auto" else "checked-auto"),
                 "-Dtlc.gpu.generic.execution.report=true", "-Dtlc.gpu.checked.semantic.backend=host",
                 "-Dtlc.gpu.checked.generic.enabled=false",
                 "-Dtlc.gpu.checked.safety.enabled=" + str(backend.startswith("safety-")).lower(),
                 "-Dtlc.gpu.generic.frontier=gpu-segmented", "-Dtlc.gpu.generic.drain=false",
                 "-Dtlc.gpu.generic.gc.enabled=false", "-Dtlc.gpu.generic.batch.states=65536",
                 "-Dtlc.gpu.generic.frontier.segment.max.states=65536",
                 "-Dtlc.gpu.generic.gpu.segment.accepted.max.states=262144",
                 "-Dtlc.gpu.generic.gpu.segment.output.max.states=65536",
                 "-Dtlc.gpu.generic.gpu.segment.output.heap.words=4194304",
                 "-Dtlc.gpu.generic.gpu.segment.share.capacity=262144",
                 "-Dtlc.gpu.generic.stack.bytes=65536", "-Dtlc.gpu.generic.max.states=65536",
                 "-Dtlc.gpu.generic.hash.capacity=67108864", "-Dtlc.gpu.generic.heap.extra.words=67108864",
                 "-Dtlc.gpu.checked.safety.frontier.native=" + str(args.kind == "benchmark").lower(),
                 "-Dtlc.gpu.checked.live.direct=true", "-Dtlc.gpu.checked.live.gpu.trim=true"]
    for option in args.java_option:
        if not option.startswith(("-D", "-Xms", "-Xmx")) or option.startswith(
                ("-Dtlc2.TLCGlobals.useGPU=", "-Dtlc.validation.", "-Dtlc.gpu.generic.execution.profile=",
                 "-Dtlc.gpu.checked.safety.enabled=", "-Dtlc.gpu.checked.generic.enabled=",
                 "-Dtlc.gpu.checked.semantic.backend=", "-Dtlc.gpu.checked.safety.frontier.native=")):
            raise ValueError("option would alter the controlled validation backend: " + option)
    opts += args.java_option
    cmd = [args.java] + opts + ["-jar", str(REPO / JAR), "-noGenerateSpecTE", "-workers", "1", "-fp", "80",
           "-seed", "-4330492216481199137", "-checkpoint", "0", "-metadir", str(directory / "states"),
           "-config", str(args.config), "-modelcheck", str(args.model)]
    # -deadlock deliberately omitted: it disables TLC deadlock checking.
    return cmd, env


def outcome(log):
    if "Model checking completed. No error has been found." in log:
        return "success"
    for name, pattern in (("invariant", r"Error: Invariant .* is violated|checked GPU invariant .*violated"),
                          ("action", r"Error: Action property .* is violated|action property .*violated"),
                          ("deadlock", r"Deadlock reached|deadlock detected"),
                          ("liveness", r"Temporal properties were violated|temporal property .*violated")):
        if re.search(pattern, log, re.IGNORECASE):
            return name
    return "failed"


def summary(log):
    totals = re.findall(r"(\d+) states generated, (\d+) distinct states found, (\d+) states left on queue", log)
    depth = re.findall(r"The depth of the complete state graph search is (\d+)", log)
    return {"outcome": outcome(log), "totals": list(map(int, totals[-1])) if totals else None,
            "depth": int(depth[-1]) if depth else None,
            "fallback": bool(re.search(r"fallback before BFS:|GPU semantic (?:backend )?fallback:", log)),
            "coverage": [line for line in log.splitlines() if line.startswith("GPU semantic coverage:")],
            "profiles": [line for line in log.splitlines() if line.startswith("GPU safety profile")
                         or line.startswith("GPU safety hot profile") or line.startswith("GPU safety action sample:")
                         or line.startswith("GPU safety action hotspot:") or line.startswith("GPU safety action kernel timing:")
                         or line.startswith("GPU safety partial action:") or line.startswith("GPU safety split device timing:")],
            "failure_capture": [line for line in log.splitlines()
                                if line.startswith("GPU safety first failure:") or line.startswith("GPU safety failure replay:")],
            "trace_reported": bool(re.search(r"constitutes a counter-example|The behavior up to this point is", log))}


def run(args):
    output = args.output.resolve()
    snapshot(output, args.model, args.config)
    cmd, env = command(args, output)
    compute_controls = {"prepared_actions": env.get("TLC_GPU_SAFETY_PREPARED_ACTIONS", ""),
                        "canonical_pipeline": env["TLC_GPU_SAFETY_CANONICAL_PIPELINE"],
                        "split_checks": env["TLC_GPU_SAFETY_SPLIT_CHECKS"]}
    write_json(output / "command.json", {"argv": cmd, "environment": {k: v for k, v in env.items()
        if k.startswith("TLC_GPU_SAFETY_") or k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")}})
    write_json(output / "run.json", {"backend": args.backend, "kind": args.kind,
        "expected": args.expect, "executed": False, "validation": "pending", "java_options": args.java_option,
        "compute_controls": compute_controls})
    if args.dry_run:
        print("Prepared:", output / "command.json")
        return 0
    if args.kind == "benchmark" and args.expect == "success":
        if args.verified_by is None:
            raise ValueError("benchmark requires --verified-by pointing to a passing verification comparison")
        proof = json.loads(args.verified_by.read_text())
        baseline = json.loads((output / "baseline.json").read_text())
        signature = input_signature(baseline)
        artifacts = baseline["artifacts"]
        if (proof.get("result") != "PASS_FINGERPRINTS" or proof.get("input_signature") != signature
                or proof.get("artifacts") != artifacts or args.backend not in proof.get("backends", [])
                or proof.get("java_options", []) != args.java_option):
            raise ValueError("verification record does not match these inputs/artifacts/backend")
        if args.backend == "safety-prepared" and proof.get("compute_controls", {}).get(args.backend) != compute_controls:
            raise ValueError("verification record used different prepared action IDs")
    started = time.monotonic()
    with (output / "run.log").open("w") as log:
        process = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, universal_newlines=True)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    result = summary((output / "run.log").read_text())
    expected_backend = BACKENDS[args.backend]
    selected = not expected_backend or "backend=" + expected_backend + "," in (output / "run.log").read_text()
    accepted = result["outcome"] == args.expect and selected and not result["fallback"]
    accepted &= code == 0 if args.expect == "success" else code != 0
    write_json(output / "run.json", dict(result, backend=args.backend, kind=args.kind,
        executed=True, expected=args.expect, elapsed_seconds=time.monotonic() - started,
        exit_code=code, java_options=args.java_option, compute_controls=compute_controls,
        validation="PASS" if accepted else "FAIL"))
    return 0 if accepted else 1


def input_signature(baseline):
    return {key: baseline[key] for key in ("sources", "specifications", "config_sha256", "model_sha256", "fp", "seed")}


def read_layers(root):
    manifest = dict(line.split("=", 1) for line in (root / "layers/manifest.txt").read_text().splitlines())
    if manifest.get("format") != "tlc-canonical-fingerprint-layer-v1":
        raise ValueError("canonical fingerprint format required: " + str(root))
    layers = {}
    for path in sorted((root / "layers").glob("layer-*.fps")):
        values = path.read_text().splitlines()
        if any(not re.fullmatch(r"[0-9a-f]{16}", value) for value in values):
            raise ValueError("invalid fingerprint: " + str(path))
        layers[int(path.stem.split("-")[1])] = collections.Counter(values)
    if not layers or sorted(layers) != list(range(max(layers) + 1)):
        raise ValueError("missing/noncontiguous layers: " + str(root))
    return manifest["polynomial"], layers


def compare(args):
    baselines = [json.loads((root / "baseline.json").read_text()) for root in args.runs]
    runs = [json.loads((root / "run.json").read_text()) for root in args.runs]
    for root, entry in zip(args.runs, runs):
        if not entry.get("executed") or entry.get("validation") != "PASS" or entry["kind"] != "verify":
            raise ValueError("unverified, unexecuted or timing run: " + str(root))
    if any(input_signature(b) != input_signature(baselines[0]) or b["artifacts"] != baselines[0]["artifacts"]
           for b in baselines[1:]):
        raise ValueError("configuration, sources or artifacts differ")
    if any(r.get("java_options", []) != runs[0].get("java_options", []) for r in runs[1:]):
        raise ValueError("custom JVM options differ")
    if not any(r["backend"] == "cpu" for r in runs):
        raise ValueError("CPU reference required")
    failed = len(set(r["outcome"] for r in runs)) != 1
    report = {"input_signature": input_signature(baselines[0]), "artifacts": baselines[0]["artifacts"],
              "backends": [r["backend"] for r in runs], "layers": [],
              "java_options": runs[0].get("java_options", []),
              "compute_controls": {r["backend"]: r.get("compute_controls", {}) for r in runs},
              "full_state_equivalence": "NOT_ESTABLISHED", "counterexample_equivalence": "NOT_ESTABLISHED"}
    if runs[0]["outcome"] == "success":
        failed |= any((r["totals"], r["depth"]) != (runs[0]["totals"], runs[0]["depth"]) for r in runs[1:])
        data = [read_layers(root) for root in args.runs]
        failed |= any(p != data[0][0] for p, _ in data[1:])
        for run_entry, (_, layers) in zip(runs, data):
            if not run_entry["totals"] or sum(sum(c.values()) for c in layers.values()) != run_entry["totals"][1]:
                raise ValueError("layer totals disagree with distinct")
        for depth in sorted(set().union(*(set(layers) for _, layers in data))):
            layer = [layers.get(depth, collections.Counter()) for _, layers in data]
            equal = all(c == layer[0] for c in layer[1:]) and all(v == 1 for c in layer for v in c.values())
            failed |= not equal
            report["layers"].append({"depth": depth, "equal": equal, "counts": [sum(c.values()) for c in layer]})
        result = "FAIL" if failed else "PASS_FINGERPRINTS"
    else:
        result = "FAIL" if failed else "PASS_ERROR_CLASS_ONLY"
    report["result"] = result
    write_json(args.report, report)
    print(result + "; full-state and counterexample equivalence are not established")
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    for name in ("snapshot", "run"):
        p = commands.add_parser(name)
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--model", type=Path, default=REPO / "experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.tla")
        p.add_argument("--config", type=Path, default=REPO / "experiment/simple/MultiPaxos-SMR/MultiPaxos_MC.cfg")
        if name == "snapshot":
            p.add_argument("--copy-artifacts", action="store_true")
        else:
            p.add_argument("--backend", required=True, choices=sorted(BACKENDS))
            p.add_argument("--kind", choices=("verify", "benchmark"), default="verify")
            p.add_argument("--java", default="/usr/local/jdk/jdk-12/bin/java")
            p.add_argument("--device", default="1")
            p.add_argument("--java-option", action="append", default=[])
            p.add_argument("--expect", choices=("success", "invariant", "action", "deadlock", "liveness"), default="success")
            p.add_argument("--profile", action="store_true")
            p.add_argument("--prepared-actions")
            p.add_argument("--sample-every", type=int, default=128)
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--verified-by", type=Path)
    p = commands.add_parser("compare")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if args.command in ("snapshot", "run"):
        args.model = args.model.resolve(strict=True)
        args.config = args.config.resolve(strict=True)
    try:
        if args.command == "snapshot":
            snapshot(args.output.resolve(), args.model, args.config, args.copy_artifacts)
            return 0
        if args.command == "run":
            return run(args)
        if args.command == "compare":
            return compare(args)
        parser.error("a subcommand is required")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, "FAILED: " + str(error) + "\n")


if __name__ == "__main__":
    sys.exit(main())
