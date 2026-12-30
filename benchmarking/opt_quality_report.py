#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Per-descent solution quality, PGD against L-BFGS-B, from benchmarking/ab_bench.sh output.

Usage:
    python benchmarking/opt_quality_report.py <run dir>/stdout/* [...]

The best-in-the-time-limit comparison (benchmarking/ab_report.py) mixes descent quality with throughput: PGD runs
several times more descents in the same time. This report separates them, for each (instance, configuration,
batch, seed) that has both optimisers:

  paired      the first batch only. Both optimisers start it from identical points (the starting points come from
              a key sequence that depends only on the seed) under identical, uniform clause weights, so each
              start is a matched pair: the share of starts where L-BFGS-B ends with fewer unsatisfied clauses
              than PGD (L<P), as many (L=P) or more (L>P), and the mean difference (L - P); and the mean
              difference in the continuous objective each descent ended at (X-RAWEVAL, same weights in both),
              which separates "descends less far" from "ends as far down, but rounds worse". Later batches are
              not paired: clause reweighting makes each run's weights depend on its own results.
  per desc.   all descents of the run: median and 10th percentile of the unsatisfied count, the share of
              descents within 5% of the run's best (above 0), and iterations per descent.
  equal N     the best result within the first N descents of each run, N = the smaller run's descent count:
              quality at equal descent effort rather than equal time.
  solved      descents ending with no unsatisfied clauses (solutions), per 1000 descents.

Unsatisfied counts are AFSAT's per-descent X-RAWUNSAT; with fuzzing off (the default) there is one per start.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

KEPT = ("X-RAWUNSAT", "X-RAWITER", "X-RAWEVAL")


def stdout_reps(path: str):
    """(input file, REP label, kept metrics) per run, streamed (see benchmarking/ab_report.py)."""
    name, rep, metrics = "", None, {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("INPUT_FILE=") or line.startswith("REP="):
                if rep is not None:
                    yield name, rep, metrics
                if line.startswith("INPUT_FILE="):
                    name, rep, metrics = line.split("=", 1)[1].strip(), None, {}
                else:
                    rep, metrics = line.split("=", 1)[1].strip(), {}
            elif rep is not None and "X-" in line:
                key, _, value = line[line.index("X-"):].partition(" ")
                if key in KEPT:
                    metrics[key] = np.fromstring(value.strip().strip("[]"), sep=",")
    if rep is not None:
        yield name, rep, metrics


def load(paths: list[str]) -> dict:
    runs: dict = defaultdict(dict)
    for path in paths:
        for input_file, rep, metrics in stdout_reps(path):
            label = dict(kv.split("=", 1) for kv in rep.split(",") if "=" in kv)
            if "cfg" not in label or "X-RAWUNSAT" not in metrics or not metrics["X-RAWUNSAT"].size:
                continue
            key = (os.path.basename(input_file) or "?", label["cfg"], int(label["batch"]), label.get("seed", "1"))
            runs[key][label["opt"]] = metrics
    return runs


def describe(unsat: np.ndarray) -> str:
    best = unsat.min()
    near = np.mean(unsat <= best * 1.05) if best > 0 else np.mean(unsat == 0)
    return f"{np.median(unsat):7.1f} {np.percentile(unsat, 10):7.1f} {100 * near:5.1f}%"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    runs = load(sys.argv[1:])
    pairs = {k: v for k, v in runs.items() if "pgd" in v and "lbfgsb" in v}
    if not pairs:
        print("no (instance, configuration, batch, seed) with both pgd and lbfgsb runs found")
        return 1
    print(f"{'':40}|{'paired: first batch, same starts':^48}|{'per descent: median  p10  near-best':^47}|"
          f"{'equal N':^20}|{'solved/1000':^13}")
    print(f"{'instance':24} {'cfg':4} {'batch':>5} {'seed':>4}| {'L<P':>6} {'L=P':>6} {'L>P':>6} {'mean L-P':>10} {'obj L-P':>10} |"
          f" {'PGD':^20} {'L-BFGS-B':^20} {'it/d P/L':>9}| {'N':>6} {'P':>5} {'L':>5} | {'P':>5} {'L':>5}")
    shares = defaultdict(list)
    for key in sorted(pairs):
        name, cfg, batch, seed = key
        p, lb = pairs[key]["pgd"]["X-RAWUNSAT"], pairs[key]["lbfgsb"]["X-RAWUNSAT"]
        p_it = pairs[key]["pgd"].get("X-RAWITER", np.array([np.nan]))
        l_it = pairs[key]["lbfgsb"].get("X-RAWITER", np.array([np.nan]))
        first = min(batch, p.size, lb.size)
        d = lb[:first] - p[:first]
        p_ev = pairs[key]["pgd"].get("X-RAWEVAL", np.array([]))
        l_ev = pairs[key]["lbfgsb"].get("X-RAWEVAL", np.array([]))
        dev = (l_ev[:first] - p_ev[:first]).mean() if min(p_ev.size, l_ev.size) >= first else float("nan")
        lt, eq, gt = (100 * np.mean(d < 0), 100 * np.mean(d == 0), 100 * np.mean(d > 0))
        n = min(p.size, lb.size)
        print(f"{name[:24]:24} {cfg:4} {batch:5d} {seed:>4}| {lt:5.1f}% {eq:5.1f}% {gt:5.1f}% {d.mean():10.2f} {dev:10.2f} |"
              f" {describe(p)} {describe(lb)} {np.mean(p_it):4.0f}/{np.mean(l_it):<4.0f}|"
              f" {n:6d} {p[:n].min():5.0f} {lb[:n].min():5.0f} |"
              f" {1000 * np.mean(p == 0):5.1f} {1000 * np.mean(lb == 0):5.1f}")
        shares[(cfg, batch)].append((lt, gt, d.mean(), dev))
    print("\nfirst-batch pairs, mean over instances and seeds: share of starts where L-BFGS-B ends better / worse,"
          " mean (L - P) unsatisfied and (L - P) objective")
    for cfg, batch in sorted(shares):
        v = np.array(shares[(cfg, batch)])
        print(f"  {cfg:4} batch {batch:5d}: better {v[:, 0].mean():5.1f}%  worse {v[:, 1].mean():5.1f}%"
              f"  mean L-P {v[:, 2].mean():+8.2f}  objective L-P {np.nanmean(v[:, 3]):+9.2f}   (n={len(v)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
