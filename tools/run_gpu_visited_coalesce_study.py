#!/usr/bin/env python3
"""Fresh-process serial L20 comparison. Run verify before dev/holdout."""
import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "rm7": ("TwoPhase.tla", "TwoPhaseRM7.cfg"),
    "rm11": ("TwoPhase.tla", "TwoPhase.cfg"),
    "mcpaxos": ("MCPaxos.tla", "MCPaxos.cfg"),
    "dijkstra": ("experiment/simple/Dijkstra/MC.tla", "MC.cfg"),
    "slush": ("experiment/middle/Slush/Slush.tla", "SlushMedium.cfg"),
    "byzantine": ("experiment/middle/Byzantine/bcastFolklore.tla", "bcastFolklore.cfg"),
    "coffee": ("experiment/simple/CoffeeCan/CoffeeCan.tla", "CoffeeCan3000Beans.cfg"),
}
FIXTURES = ROOT / "gpu_generic_tests/new_legacy64"
LAYER = re.compile(r"^GPU progress: .*?depth=(\d+), frontier=(\d+), generated=(\d+), distinct=(\d+),", re.M)
TOTAL = re.compile(r"^(\d+) states generated, (\d+) distinct states found, (\d+) states left on queue\.", re.M)
VERSION = ROOT / "dist/rust-l20"
PROPERTIES = {
    "InitialInvariant": (12, r"InitiallyFalse.*violated|InitiallyFalse is violated|Invariant InitiallyFalse"),
    "SuccessorInvariant": (12, r"EventuallyFalse.*violated|checked GPU invariant .*violated"),
    "VisitedAction": (13, r"Action property .*violated|checked GPU action property .*violated"),
    "Deadlock": (11, r"Deadlock reached|checked GPU deadlock"),
    "VisitedLivenessViolation": (13, r"Temporal properties were violated"),
    "GuardGap": (12, r"Invariant Good is violated"),
}


def files(name, root):
    if name == "GuardGap":
        path = ROOT / "states/fast-anything-semantics.u9RwoDsY/GuardGap.tla"
        return path, path.with_suffix(".cfg")
    if name in PROPERTIES:
        return FIXTURES / "VisitedProbe.tla", FIXTURES / f"{name}.cfg"
    tla, cfg = MODELS[name]
    spec = ROOT / tla
    return spec, ROOT / cfg if name.startswith("rm") or name == "mcpaxos" else spec.parent / cfg


def run(out, bundle, name, arm, trial, dump=False, diagnostic=False):
    dest = out / f"{name}-{trial}-{arm}"
    dest.mkdir()
    spec, cfg = files(name, out)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TLC_GPU_", "TLC_BUILD_", "CUDA_"))
           and k not in ("JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS", "JAVA_HOME")}
    env.update(CUDA_VISIBLE_DEVICES="0", TLC_GPU_RUST_IR="1",
               TLC_GPU_CHECKED_SOURCE_SCHEDULING="1", TMPDIR=str(dest))
    if dump:
        env["JAVA_TOOL_OPTIONS"] = "-Dtlc.validation.dump.dir=" + str(dest / "layers")
    if arm == "cpu":
        cmd = ["java", "-Xms512m", "-Xmx32g", "-XX:+UseParallelGC", "-Dtlc2.TLCGlobals.useGPU=false",
               "-jar", str(VERSION / "lib/tla2tools.jar"), "-workers", "1", "-fp", "80",
               "-seed", "-4330492216481199137", "-checkpoint", "0", "-noGenerateSpecTE",
               "-metadir", str(dest / "states"), "-config", str(cfg), "-modelcheck", str(spec)]
    else:
        env["TLC_GPU_VISITED_COALESCE"] = "1" if arm == "on" else "0"
        if name in PROPERTIES:
            # Reach the slab path with only 4 pages.
            env["TLC_GPU_HASH_CAPACITY"] = "4194304"
        use = (out.parent / "diag-package") if diagnostic else VERSION if arm == "base" else bundle
        cmd = [str(use / "tlc-gpu"), str(spec), str(cfg)]
    usage = subprocess.check_output(["du", "-s", str(out.parent)], text=True)
    if int(usage.split()[0]) > 30 * 1024 * 1024:
        raise RuntimeError("30 GiB experiment disk budget")
    command = ["timeout", "-k", "20s", "480s", *cmd]
    relevant = {k: v for k, v in env.items() if k.startswith(("TLC_GPU_", "CUDA_")) or k in ("TMPDIR", "JAVA_TOOL_OPTIONS")}
    (dest / "command.txt").write_text(shlex.join(["env", *[f"{k}={v}" for k, v in relevant.items()], *command]) + "\n")
    start = time.monotonic()
    with (dest / "output.log").open("w") as log:
        rc = subprocess.run(command, env=env, cwd=dest, stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.monotonic() - start
    log = (dest / "output.log").read_text(errors="replace")
    layers = LAYER.findall(log)
    (dest / "layers.tsv").write_text("".join("\t".join(row) + "\n" for row in layers))
    totals = TOTAL.findall(log)
    depth = re.findall(r"^The depth of the complete state graph search is (\d+)", log, re.M)
    finished = re.findall(r"^Finished in (.*?) at ", log, re.M)
    row = dict(model=name, arm=arm, trial=trial, exit=rc, wall=round(wall, 4), totals=totals[-1:],
               depth=depth[-1:], finished=finished[-1:], layer_count=len(layers),
               result="pass" if rc == 0 and "Model checking completed. No error has been found." in log
               else "timeout" if rc in (124, 137) else "other",
               strategy=re.findall(r"^GPU visited allocation: (.*)", log, re.M), path=str(dest))
    if name in PROPERTIES and rc not in (0, 124, 137) and re.search(PROPERTIES[name][1], log, re.I):
        row["result"] = "expected violation"
    print(json.dumps(row), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("phase", choices=("verify", "dev", "held", "diagnostic"))
    p.add_argument("--models", nargs="+", choices=MODELS)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--arms", nargs="+", choices=("base", "off", "on"), default=("base", "on"))
    p.add_argument("--tag", default="")
    args = p.parse_args()
    study = args.study.resolve()
    if args.phase == "held":
        subprocess.run(["sha256sum", "-c", str(study / "candidate.freeze")], cwd=ROOT, check=True)
        subprocess.run(["sha256sum", "-c", str(study / "inputs.sha256")], cwd=ROOT, check=True)
    out = study / (args.phase + args.tag)
    out.mkdir()
    with (ROOT / "states/formal-legacy64/gpu0.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.phase == "verify":
            for name in ("rm7", *PROPERTIES):
                for arm in ("cpu", "base", "off", "on"):
                    run(out, study / "candidate", name, arm, 1, dump=name == "rm7")
        elif args.phase == "diagnostic":
            for name in args.models or ("rm7", "dijkstra", "mcpaxos"):
                run(out, study / "candidate", name, "off", 1, diagnostic=True)
        else:
            for name in args.models or (("slush", "byzantine", "coffee") if args.phase == "held"
                                        else ("rm7", "dijkstra", "mcpaxos", "rm11")):
                for trial in range(1, args.reps + 1):
                    rows = []
                    for arm in args.arms if trial % 2 else reversed(args.arms):
                        rows.append(run(out, study / "candidate", name, arm, trial))
                    if not any(r["result"] == "pass" for r in rows):
                        break


if __name__ == "__main__":
    main()
