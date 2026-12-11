#!/usr/bin/env python3
"""Summarize benchmark JSONL, refusing to credit incomplete checks."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def spread(values):
    return median(abs(v - median(values)) for v in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    groups = defaultdict(lambda: defaultdict(list))
    for path in args.logs:
        for line in path.read_text().splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                groups[row["model"]][row["arm"]].append(row)
    ratios, wins, regressions, incomplete = [], 0, 0, 0
    for model, arms in groups.items():
        print(model)
        for arm, rows in arms.items():
            print(f"  {arm}: " + ", ".join(f"{r['wall']:.3f}s ({r['result']})" for r in rows))
        both = [arms[arm] for arm in ("base", "on")]
        if len(both[0]) != len(both[1]) or min(map(len, both)) < 3 or any(
            r["result"] != "pass" or not r["totals"] or r["totals"][0][2] != "0"
            for r in sum(both, [])
        ):
            incomplete += 1
            print("  incomplete; excluded from speed aggregate")
            continue
        first = both[0][0]
        layers = (Path(first["path"]) / "layers.tsv").read_bytes()
        if not layers or any(
            (Path(r["path"]) / "layers.tsv").read_bytes() != layers
            or r["totals"] != first["totals"] or r["depth"] != first["depth"]
            for r in sum(both, [])
        ):
            incomplete += 1
            print("  state counts/results differ; excluded from speed aggregate")
            continue
        times = [[r["wall"] for r in rows] for rows in both]
        a, b = map(median, times)
        paired = [r["wall"] - s["wall"] for r, s in zip(*both) if r["trial"] == s["trial"]]
        guard = max(map(spread, times))
        win = (a-b) / a >= .05 and len(paired) == len(times[0]) and min(paired) > 0 and a-b > guard
        regression = (b-a) / a > .03 and max(paired) < 0 and b-a > guard
        ratios.append(a/b)
        wins += win
        regressions += regression
        verdict = "win" if win else "regression" if regression else "no qualifying win"
        print(f"  {a:.3f}s -> {b:.3f}s, {a/b:.4f}x, {(a-b)/a:+.2%} less wall, {verdict}; layer counts match")
    if ratios:
        print(f"completed model geomean={math.exp(sum(map(math.log, ratios))/len(ratios)):.4f}x; "
              f"wins={wins}, regressions={regressions}, incomplete={incomplete}")


if __name__ == "__main__":
    main()
