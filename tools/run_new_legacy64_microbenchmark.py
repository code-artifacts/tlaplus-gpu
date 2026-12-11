#!/usr/bin/env python3
"""Compare mode 4 on two L20 builds using Nsight Systems kernel timestamps."""

import argparse
import csv
import os
from pathlib import Path
import shlex
import sqlite3
from statistics import median
import subprocess


def run_arm(repo, out, lib, classes):
    out.mkdir()
    options = [
        "-Dtlc2.TLCGlobals.useGPU=true",
        "-Dtlc.gpu.generic.force=true",
        "-Dtlc.gpu.generic.execution.profile=checked-auto",
        "-Dtlc.gpu.checked.semantic.backend=unified",
        "-Dtlc.gpu.checked.identity=new-legacy64",
        "-Dtlc.gpu.generic.frontier=gpu-segmented",
        "-Dtlc.gpu.generic.heap.extra.words=4194304",
        "-Dtlc.gpu.generic.max.states=1024",
        "-Dtlc.gpu.generic.hash.capacity=2048",
        "-Dtlc.gpu.generic.stack.bytes=98304",
    ]
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("TLC_", "CUDA_"))
           and key not in {"JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS", "_JAVA_OPTIONS", "LD_LIBRARY_PATH"}}
    env.update(CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=f"{lib}:/usr/local/cuda/lib64")
    command = [
        "nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "--stats=false",
        "-o", str(out / "trace"), "java", f"-Djava.library.path={lib}",
        f"-Djava.io.tmpdir={out}", *options, "-cp", f"{classes}:{lib / 'tla2tools.jar'}",
        "tlc2.tool.gpu.GpuNewLegacy64Microbenchmark",
    ]
    (out / "command.sh").write_text(shlex.join(["env", f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}",
                                               f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}", *command]) + "\n")
    with (out / "run.log").open("w") as log:
        subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    database = out / "trace.sqlite"
    subprocess.run(["nsys", "export", "--type=sqlite", "--output", str(database),
                    str(out / "trace.nsys-rep")], stdout=subprocess.DEVNULL, check=True)
    with sqlite3.connect(database) as connection:
        times = connection.execute("""
            SELECT end - start
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            JOIN StringIds ON demangledName = id
            WHERE value LIKE '%gpuSemanticValidationIdentityKernel%'
            ORDER BY start
        """).fetchall()
    samples = [line.split()[1:] for line in (out / "run.log").read_text().splitlines()
               if line.startswith("SAMPLE ")]
    if len(samples) != len(times) or not samples:
        raise RuntimeError(f"{out}: mismatched validation kernel and Java sample counts")
    return [(name, int(states), kernel_ns, int(wall_ns)) for
            (name, stage, states, wall_ns, _), (kernel_ns,) in zip(samples, times) if stage == "measure"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    classes = out / "classes"
    classes.mkdir(parents=True)
    libs = {"before": args.baseline.resolve(), "after": args.candidate.resolve()}
    subprocess.run(["javac", "--release", "11", "-cp", str(libs["after"] / "tla2tools.jar"),
                    "-d", str(classes), *(str(repo / f"tools/{name}.java") for name in (
                        "GpuNewLegacy64Microbenchmark", "GpuLegacy64Checks", "GpuCurrentFrontierOracle",
                        "GpuModelWorkloadProbe"))], check=True)
    data = {}
    with (out / "samples.tsv").open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["case", "trial", "arm", "states", "kernel_ns", "jni_wall_ns"])
        for trial, order in enumerate([("before", "after"), ("after", "before")], 1):
            for arm in order:
                for name, states, elapsed, wall in run_arm(repo, out / f"{trial}-{arm}", libs[arm], classes):
                    writer.writerow([name, trial, arm, states, elapsed, wall])
                    data.setdefault(name, {}).setdefault(arm, []).append(elapsed)
                file.flush()
    with (out / "summary.tsv").open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["case", "samples_per_arm", "before_us", "after_us", "change_percent"])
        for name, arms in data.items():
            before, after = median(arms["before"]) / 1000, median(arms["after"]) / 1000
            writer.writerow([name, len(arms["before"]), f"{before:.3f}", f"{after:.3f}",
                             f"{(after / before - 1) * 100:.2f}"])


if __name__ == "__main__":
    main()
