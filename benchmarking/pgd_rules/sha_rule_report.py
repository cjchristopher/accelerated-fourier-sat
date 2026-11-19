#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""Compare PGD update rules on SHA-1 preimage instances from harvested runs (benchmarking/harvest_runs.py format).

    python benchmarking/pgd_rules/sha_rule_report.py <harvest dir> [--resamples 10000] [--seed 0]

No run is expected to solve, so the measure is X-BEST, the fewest unsatisfied clauses a run reached (lower is
better). Reads afsat_sha_rule_<rule>_<date>_<time>.txt, one file per rule, each covering every instance with several
repetitions. Prints:
  - per instance and rule, the mean (minimum) of X-BEST over the repetitions;
  - for each pair of rules, the mean over instances of the difference in the per-instance mean, with a bootstrap
    95% CI over instances and the number of instances on which the first rule is better;
  - the median number of batches per run, by rule.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import os
import re
from collections import defaultdict

import numpy as np


def load(path: str) -> dict[str, list[tuple[int, int | None]]]:
    """instance -> list of (best unsatisfied, batches) per repetition."""
    runs: dict[str, list[list]] = defaultdict(list)
    inst, cur = None, None
    for line in open(path):
        line = line.strip()
        if line.startswith("INPUT_FILE="):
            inst = os.path.basename(line.split("=", 1)[1])
        elif line.startswith("REP="):
            cur = [None, None]
            runs[inst].append(cur)
        elif cur is None:
            continue
        elif line.startswith("X-BEST"):
            cur[0] = int(line.split()[1])
        elif line.startswith("X-BATCHES"):
            cur[1] = int(line.split()[1])
    return {i: [(b, n) for b, n in rs if b is not None] for i, rs in runs.items()}


def hb_of(inst: str) -> int:
    m = re.search(r"_hb(\d+)_", inst)
    return int(m.group(1)) if m else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("harvest")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rules: dict[str, dict] = {}
    for f in sorted(glob.glob(os.path.join(args.harvest, "afsat_sha_rule_*.txt"))):
        m = re.match(r"afsat_sha_rule_(.+)_\d{6}_\d{6}\.txt$", os.path.basename(f))
        if m and not f.endswith(".pbs.txt"):
            rules[m.group(1)] = load(f)
    order = [r for r in ("fista", "spg", "fista_spg") if r in rules] + sorted(set(rules) - {"fista", "spg", "fista_spg"})
    insts = sorted(set.intersection(*(set(v) for v in rules.values())), key=hb_of)
    n_runs = sum(len(rules[r][i]) for r in order for i in insts)
    solved = sum(b == 0 for r in order for i in insts for b, _ in rules[r][i])
    print(f"{len(insts)} instances, rules {', '.join(order)}; {n_runs} runs, {solved} solved. "
          f"X-BEST (fewest unsatisfied clauses), mean (minimum) over repetitions:\n")
    print(f"{'instance':10s} " + " ".join(f"{r:>14s}" for r in order))
    means = {r: np.array([np.mean([b for b, _ in rules[r][i]]) for i in insts]) for r in order}
    for k, i in enumerate(insts):
        cells = [f"{means[r][k]:7.1f} ({min(b for b, _ in rules[r][i]):4d})" for r in order]
        print(f"{'hb' + str(hb_of(i)):10s} " + " ".join(f"{c:>14s}" for c in cells))

    rng = np.random.default_rng(args.seed)
    print(f"\nPaired differences in the per-instance mean (bootstrap 95% CI over instances, {args.resamples} resamples):")
    for a, b in itertools.combinations(order, 2):
        for first, second in ((b, a),):  # later rule minus earlier, e.g. spg - fista
            d = means[first] - means[second]
            boot = rng.choice(d, size=(args.resamples, len(d)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rel = 100 * d.mean() / means[second].mean()
            print(f"  {first} - {second}: {d.mean():+.1f} ({rel:+.1f}%), CI {lo:+.1f} to {hi:+.1f}; "
                  f"{first} better on {int((d < 0).sum())}/{len(d)}")

    print("\nMedian batches per run:")
    for r in order:
        batches = [n for i in insts for _, n in rules[r][i] if n is not None]
        print(f"  {r}: {np.median(batches):.0f}")


if __name__ == "__main__":
    main()
