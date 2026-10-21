#!/usr/bin/env python3
"""Compare CPU, host, GPU-semantic and optional unified canonical BFS layers."""

import argparse
import collections
import hashlib
import re
from pathlib import Path


def read_run(directory, backend):
    root = Path(directory)
    log = (root / "run.log").read_text(encoding="utf-8")
    if "Model checking completed. No error has been found." not in log:
        raise ValueError(f"{root}: successful completion missing")
    if backend == "gpu" and "backend=CHECKED_AUTO_GPU_SEMANTIC," not in log:
        raise ValueError(f"{root}: GPU semantic backend was not active")
    if backend == "host" and "backend=CHECKED_AUTO," not in log:
        raise ValueError(f"{root}: host checked-auto backend was not active")
    if backend == "unified" and "backend=CHECKED_AUTO_UNIFIED," not in log:
        raise ValueError(f"{root}: unified backend was not active")
    if backend == "cpu" and "GPU progress:" in log:
        raise ValueError(f"{root}: CPU reference used a GPU backend")
    if backend == "gpu" and any(marker in log for marker in (
            "enabled=false", "GPU semantic liveness fallback:",
            "reverting to the existing checked-auto SCC", "GPU CSR direct liveness fallback:")):
        raise ValueError(f"{root}: semantic fallback occurred; this is not a GPU-only run")
    totals = re.findall(r"(\d+) states generated, (\d+) distinct states found, (\d+) states left on queue", log)
    depths = re.findall(r"The depth of the complete state graph search is (\d+)", log)
    if not totals or not depths or int(totals[-1][2]) != 0:
        raise ValueError(f"{root}: final counters or exhausted queue missing")
    manifest = dict(line.split("=", 1) for line in
                    (root / "layers" / "manifest.txt").read_text(encoding="utf-8").splitlines())
    if manifest.get("format") != "tlc-canonical-fingerprint-layer-v1":
        raise ValueError(f"{root}: canonical fingerprint manifest missing")
    layers = {}
    for path in sorted((root / "layers").glob("layer-*.fps")):
        depth = int(path.stem.split("-")[1])
        with path.open(encoding="ascii") as source:
            values = [line.strip() for line in source]
        if any(re.fullmatch(r"[0-9a-f]{16}", value) is None for value in values):
            raise ValueError(f"{path}: invalid fingerprint")
        layers[depth] = collections.Counter(values)
    if not layers or sorted(layers) != list(range(max(layers) + 1)):
        raise ValueError(f"{root}: missing or noncontiguous BFS layers")
    generated, distinct, _ = map(int, totals[-1])
    if sum(sum(layer.values()) for layer in layers.values()) != distinct:
        raise ValueError(f"{root}: layer total differs from distinct counter")
    return (generated, distinct, int(depths[-1])), manifest["polynomial"], layers


def compare(directories):
    if len(directories) not in (3, 4):
        raise ValueError("expected CPU, host, GPU and optional unified run directories")
    names = ("cpu", "host", "gpu", "unified")[:len(directories)]
    runs = [read_run(directory, backend)
            for directory, backend in zip(directories, names)]
    failed = any(run[:2] != runs[0][:2] for run in runs[1:])
    for name, run in zip(names, runs):
        print(f"{name}: generated={run[0][0]} distinct={run[0][1]} depth={run[0][2]} polynomial={run[1]}")
    for depth in sorted(set().union(*(run[2] for run in runs))):
        layers = [run[2].get(depth, collections.Counter()) for run in runs]
        sets = [set(layer) for layer in layers]
        duplicates = [sum(count - 1 for count in layer.values()) for layer in layers]
        equal = all(values == sets[0] for values in sets[1:]) and not any(duplicates)
        failed |= not equal
        digest = hashlib.sha256("".join(value + "\n" for value in sorted(sets[0])).encode("ascii")).hexdigest()
        differences = " ".join(f"only_cpu_{name}={len(sets[0] - values)} "
                               f"only_{name}_cpu={len(values - sets[0])}"
                               for name, values in zip(names[1:], sets[1:]))
        print(f"layer={depth} counts={[sum(layer.values()) for layer in layers]} "
              f"{differences} "
              f"duplicates={duplicates} cpu_sha256={digest} {'PASS' if equal else 'FAIL'}")
    print("RESULT=" + ("FAIL" if failed else "PASS"))
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu")
    parser.add_argument("host")
    parser.add_argument("gpu")
    parser.add_argument("unified", nargs="?")
    args = parser.parse_args()
    try:
        directories = (args.cpu, args.host, args.gpu)
        if args.unified is not None:
            directories += (args.unified,)
        raise SystemExit(compare(directories))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"RESULT=FAIL: {error}\n")
