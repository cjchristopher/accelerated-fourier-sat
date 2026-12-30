#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Summarise a loop-strategy benchmark (benchmarking/loop_strategy_bench.sh) from the experiment manager's collected JSON.

Usage:
    python experiment_manager.py collect --group loop_strategy
    python benchmarking/loop_strategy_report.py <collected_*.json> [...]

For every (instance, optimiser, tolerance, batch) it prints throughput in descents per second (points / loop
time, so a kernel compiled mid-run is charged) under each loop strategy, the ratio to RR (rolled everywhere),
the best number of unsatisfied clauses found, and the time to first solution where there was one. It ends with
the geometric-mean throughput ratio to RR per optimiser and strategy, over unsolved runs only (a run that solves
in its first batches measures startup, not throughput).

Strategies: outer loop then line search, R = rolled, U = unrolled; "auto" is the smoothed per-batch rule and its
column also shows the batches it ran under each kernel. "esp" is the original evaluator under RR.
"""
from __future__ import annotations

import ast
import json
import math
import os
import sys
from collections import defaultdict

MODES = ["RR", "RU", "UR", "UU", "auto", "esp"]


def first_float(text) -> float:
    try:
        return float(str(text).split()[0])
    except (ValueError, IndexError):
        return float("nan")


def load(paths: list[str]) -> dict:
    runs: dict = defaultdict(dict)
    entries = [entry for path in paths for entry in json.load(open(path))]
    # Instances are named by file name, or by parent folder and file name where file names clash
    # (e.g. PLE's 40/0.hybrid and 60/0.hybrid), so that one cannot overwrite the other.
    base_counts = defaultdict(set)
    for entry in entries:
        f = entry.get("input_file", "")
        base_counts[os.path.basename(f)].add(f)
    for entry in entries:
        f = entry.get("input_file", "")
        name = os.path.basename(f) or "?"
        if len(base_counts[name]) > 1:
            name = os.path.join(os.path.basename(os.path.dirname(f)), name)
        for rep in entry.get("repetitions", []):
            label = dict(kv.split("=", 1) for kv in str(rep.get("rep", "")).split(",") if "=" in kv)
            metrics = rep.get("metrics", {})
            if "loops" not in label or not metrics:
                continue
            mode = "esp" if label.get("fe") in ("esp", "esp_full") else label["loops"]
            try:
                best = min(ast.literal_eval(metrics["X-RAWUNSAT"]))
            except (KeyError, ValueError, SyntaxError):
                best = None
            key = (name, label["opt"], label["tol"], int(label["batch"]), label.get("seed", "1"))
            runs[key][mode] = {
                "rate": first_float(metrics.get("X-RATIOLOOP")),
                "best": best,
                "ttfs": first_float(metrics.get("X-TTFS")) if "X-TTFS" in metrics else None,
                "loops": str(metrics.get("X-LOOPS", "")),
                "exit": rep.get("exit_code"),
            }
    return runs


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    runs = load(sys.argv[1:])
    if not runs:
        print("no loop-strategy runs found in the given files")
        return 1
    ratios: dict = defaultdict(list)
    print(f"{'instance':28} {'opt':6} {'tol':>6} {'batch':>5} | " + " | ".join(f"{m:^21}" for m in MODES))
    print(f"{'':49} | " + " | ".join(f"{'d/s  xRR  best/TTFS':^21}" for _ in MODES))
    for key in sorted(runs):
        name, opt, tol, batch, _seed = key
        row = runs[key]
        base = row.get("RR", {}).get("rate", float("nan"))
        cells = []
        for mode in MODES:
            r = row.get(mode)
            if r is None:
                cells.append(f"{'-':^21}")
                continue
            ratio = r["rate"] / base if base and not math.isnan(base) else float("nan")
            tail = f"T{r['ttfs']:.1f}s" if r["ttfs"] is not None else f"{r['best']}"
            cells.append(f"{r['rate']:8.1f} {ratio:5.2f} {tail:>6}")
            solved = r["ttfs"] is not None or row.get("RR", {}).get("ttfs") is not None
            if mode != "RR" and not solved and not math.isnan(ratio) and ratio > 0:
                ratios[(opt, mode)].append(ratio)
        print(f"{name[:28]:28} {opt:6} {tol:>6} {batch:5d} | " + " | ".join(cells))
        auto = row.get("auto")
        if auto and auto["loops"]:
            print(f"{'':49}   auto ran: {auto['loops']}")
    print("\ngeometric-mean throughput relative to RR (unsolved runs only; n = runs):")
    for opt in sorted({k[0] for k in ratios}):
        parts = []
        for mode in MODES[1:]:
            v = ratios.get((opt, mode))
            if v:
                gm = math.exp(sum(math.log(x) for x in v) / len(v))
                parts.append(f"{mode} {gm:.2f} (min {min(v):.2f}, max {max(v):.2f}, n={len(v)})")
        print(f"  {opt:6} " + "; ".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
