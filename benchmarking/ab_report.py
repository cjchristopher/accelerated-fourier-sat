#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Summarise an old-versus-new solver comparison (benchmarking/ab_bench.sh) from the experiment manager's collected JSON.

Usage:
    python benchmarking/ab_report.py <run dir>/stdout/* [...]      (the jobs' stdout files: fast)
    python benchmarking/ab_report.py <collected_*.json> [...]      (experiment_manager.py collect output)

The stdout files are read a line at a time, keeping only the metrics used here. AFSAT's X-RAW* lines hold
every point of every batch, so a collected JSON can run to gigabytes; it is still accepted, but must be
loaded whole.

For every (instance, optimiser, batch, seed) it prints, per configuration: throughput in descents per second
(points / loop time, X-RATIOLOOP) and its ratio to "old"; the mean iterations per descent (from X-RAWITER) and
the iteration throughput's ratio to "old" (descents/s x iterations/descent: per-iteration speed, so a
configuration whose descents merely take longer, e.g. after round-off sends PGD down a different path, is not
counted as slower); the best number of unsatisfied clauses (or the time to first solution, T<s>); and the
estimated peak device memory (X-PEAK). A run that failed (e.g. out of memory)
shows its exit code. It ends with geometric-mean ratios per optimiser and batch size, of descent and of
iteration throughput, over runs that did not solve the instance (a run that solves in its first batches
measures startup, not throughput): each configuration against "old", and "esp" against "new".
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

CONFIGS = ["old", "new", "esp"]


def first_float(text) -> float:
    try:
        return float(str(text).split()[0])
    except (ValueError, IndexError):
        return float("nan")


KEPT = ("X-RATIOLOOP", "X-TTFS", "X-PEAK", "X-RAWUNSAT", "X-RAWITER")


def logged_list(text) -> np.ndarray:
    """A logged list such as "[3, 0, 5]", parsed in C (the lists can be millions long)."""
    return np.fromstring(str(text).strip().strip("[]"), sep=",")


def min_of_list(text) -> int | None:
    values = logged_list(text)
    return int(values.min()) if values.size else None


def mean_of_list(text) -> float:
    values = logged_list(text)
    return float(values.mean()) if values.size else float("nan")


def summarise(label: dict, metrics: dict, exit_code) -> dict:
    return {
        "rate": first_float(metrics.get("X-RATIOLOOP")),
        "best": min_of_list(metrics["X-RAWUNSAT"]) if "X-RAWUNSAT" in metrics else None,
        "iters": mean_of_list(metrics["X-RAWITER"]) if "X-RAWITER" in metrics else float("nan"),
        "ttfs": first_float(metrics.get("X-TTFS")) if "X-TTFS" in metrics else None,
        "peak": first_float(metrics.get("X-PEAK")),
        "exit": exit_code,
    }


def stdout_reps(path: str):
    """(input file, REP label, kept metrics, exit code) per run, streamed from one job's stdout, parsed the way
    experiment_manager.py's collector does (INPUT_FILE=, REP=, REP_EXIT_CODE= and X- lines)."""
    name, rep, metrics, exit_code = "", None, {}, None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("INPUT_FILE="):
                if rep is not None:
                    yield name, rep, metrics, exit_code
                name, rep, metrics, exit_code = line.split("=", 1)[1].strip(), None, {}, None
            elif line.startswith("REP="):
                if rep is not None:
                    yield name, rep, metrics, exit_code
                rep, metrics, exit_code = line.split("=", 1)[1].strip(), {}, None
            elif line.startswith("REP_EXIT_CODE="):
                exit_code = int(line.split("=", 1)[1])
            elif rep is not None and "X-" in line:
                key, _, value = line[line.index("X-"):].partition(" ")
                if key in KEPT:
                    metrics[key] = value.strip()
    if rep is not None:
        yield name, rep, metrics, exit_code


def json_reps(path: str):
    for entry in json.load(open(path)):
        for rep in entry.get("repetitions", []):
            yield entry.get("input_file", ""), str(rep.get("rep", "")), rep.get("metrics", {}) or {}, rep.get("exit_code")


def load(paths: list[str]) -> dict:
    runs: dict = defaultdict(dict)
    for path in paths:
        reps = json_reps(path) if path.endswith(".json") else stdout_reps(path)
        for input_file, rep, metrics, exit_code in reps:
            label = dict(kv.split("=", 1) for kv in rep.split(",") if "=" in kv)
            if "cfg" not in label:
                continue
            key = (os.path.basename(input_file) or "?", label["opt"], int(label["batch"]), label.get("seed", "1"))
            runs[key][label["cfg"]] = summarise(label, metrics, exit_code)
    return runs


def geomean(values: list[float]) -> str:
    if not values:
        return "-"
    gm = math.exp(sum(math.log(v) for v in values) / len(values))
    return f"{gm:.2f} (min {min(values):.2f}, max {max(values):.2f}, n={len(values)})"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    runs = load(sys.argv[1:])
    if not runs:
        print("no ab_bench runs found in the given files")
        return 1
    configs = [c for c in CONFIGS if any(c in row for row in runs.values())]
    configs += sorted({c for row in runs.values() for c in row} - set(configs))
    ratios: dict = defaultdict(list)
    W = 44
    print(f"{'instance':32} {'opt':6} {'batch':>5} {'seed':>4} | " + " | ".join(f"{c:^{W}}" for c in configs))
    print(f"{'':52} | " + " | ".join(f"{'d/s   xold  it/d  it-xold  best/TTFS   peak':^{W}}" for _ in configs))
    for key in sorted(runs):
        name, opt, batch, seed = key
        row = runs[key]
        old = row.get("old", {})
        base, base_it = old.get("rate", float("nan")), old.get("rate", float("nan")) * old.get("iters", float("nan"))
        solved = any(r["ttfs"] is not None for r in row.values())
        cells = []
        for config in configs:
            r = row.get(config)
            if r is None:
                cells.append(f"{'-':^{W}}")
                continue
            if math.isnan(r["rate"]):
                cells.append(f"{'failed (exit ' + str(r['exit']) + ')':^{W}}")
                continue
            ratio = r["rate"] / base if base and not math.isnan(base) else float("nan")
            it_ratio = r["rate"] * r["iters"] / base_it if base_it and not math.isnan(base_it) else float("nan")
            tail = f"T{r['ttfs']:.1f}s" if r["ttfs"] is not None else f"{r['best']}"
            peak = f"{r['peak'] / 1e9:.2f}GB" if not math.isnan(r["peak"]) else "-"
            cells.append(f"{r['rate']:8.1f} {ratio:5.2f} {r['iters']:5.1f} {it_ratio:7.2f} {tail:>9} {peak:>7}")
            if not solved and config != "old":
                if not math.isnan(ratio) and ratio > 0:
                    ratios[(opt, batch, f"{config}/old")].append(ratio)
                if not math.isnan(it_ratio) and it_ratio > 0:
                    ratios[(opt, batch, f"{config}/old it")].append(it_ratio)
        new, esp = row.get("new", {}), row.get("esp", {})
        if not solved and new.get("rate", 0) > 0 and esp.get("rate", 0) > 0:
            ratios[(opt, batch, "esp/new")].append(esp["rate"] / new["rate"])
            it_new, it_esp = new["rate"] * new["iters"], esp["rate"] * esp["iters"]
            if it_new > 0 and it_esp > 0:
                ratios[(opt, batch, "esp/new it")].append(it_esp / it_new)
        print(f"{name[:32]:32} {opt:6} {batch:5d} {seed:>4} | " + " | ".join(cells))
    print("\ngeometric-mean throughput ratios, descents/s and (\"it\") iterations/s (unsolved runs only; n = runs):")
    for opt, batch in sorted({(k[0], k[1]) for k in ratios}):
        print(f"  {opt} batch {batch}:")
        for label in sorted({k[2] for k in ratios if k[:2] == (opt, batch)}):
            print(f"    {label:12} {geomean(ratios[(opt, batch, label)])}")
    print("  (a configuration that failed where 'old' ran, or vice versa, is not in the ratios: see the table)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
