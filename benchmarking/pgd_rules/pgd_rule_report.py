#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""Compare PGD update rules (AFSAT_PGD) from harvested benchmark runs (benchmarking/harvest_runs.py format).

    python benchmarking/pgd_rules/pgd_rule_report.py <harvest dir> [--ref <rerun 7 harvest>] [--paper <harvest>]
        [--bootstrap N [--seed S]]

Per family (cardinality, PLE) and rule, over the benchmark's instances (500 each):
  solved      instances with at least one solved repetition / all repetitions solved
  PAR-2 best  mean over instances of the best repetition's time to first solution (unsolved: 2 x timeout)
  PAR-2 mean  mean over instances of the mean over repetitions, an unsolved repetition at 2 x timeout
  wall        the same two for end-to-end wall time (REP_WALL); a killed run counts 2 x the kill limit
  s/batch     median over solved runs of time to first solution / batches
  vs fista    instances where the rule's mean time is lower / higher than the fista arm's (ties: within 1%)
Then PAR-2 (mean) by instance size. --ref adds the AAAI rerun 7 AFSAT and FFSAT arms with the same settings as
reference rows: card with reweighting (afsat_card_r7_b64_rw, ogsat_card_r7), PLE without (afsat_ple_r7_b4096_norw,
ogsat_ple_r7). --paper adds the random-seed AFSAT and FFSAT arms of the same comparison.
--bootstrap N adds, for each rule against fista, the mean over instances of the paired difference in per-instance
mean time, with a bootstrap 95% CI over instances from N resamples (overall, and by instance size for PLE).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

TIMEOUT, KILL = 180.0, 360.0


def load(path: str) -> dict[str, list[dict]]:
    """instance -> list of runs {ttfs, batches, wall, timeout}."""
    runs: dict[str, list[dict]] = defaultdict(list)
    inst, cur = None, None
    for line in open(path):
        line = line.strip()
        if line.startswith("INPUT_FILE="):
            inst = line.split("=", 1)[1]
        elif line.startswith("REP="):
            cur = {"ttfs": None, "batches": None, "wall": None, "timeout": False}
            runs[inst].append(cur)
        elif cur is None:
            continue
        elif line.startswith(("X-TTFS", "W-TTFS")):
            cur["ttfs"] = float(line.split()[1])
        elif line.startswith("X-BATCHES"):
            cur["batches"] = int(line.split()[1])
        elif line.startswith("REP_WALL="):
            cur["wall"] = float(line.split("=", 1)[1])
        elif line.startswith("REP_TIMEOUT=1"):
            cur["timeout"] = True
    return runs


def ttfs_of(r):
    return r["ttfs"] if r["ttfs"] is not None and r["ttfs"] < TIMEOUT else None


def summarise(runs: dict[str, list[dict]]) -> dict:
    best, mean, wbest, wmean, spb, any_solved, all_solved = [], [], [], [], [], 0, 0
    per_inst_mean = {}
    for inst, rs in runs.items():
        t = [ttfs_of(r) for r in rs]
        solved = [x for x in t if x is not None]
        any_solved += bool(solved)
        all_solved += len(solved) == len(rs)
        best.append(min(solved) if solved else 2 * TIMEOUT)
        m = float(np.mean([x if x is not None else 2 * TIMEOUT for x in t]))
        mean.append(m)
        per_inst_mean[inst] = m
        w = [r["wall"] if r["wall"] is not None and not r["timeout"] and ttfs_of(r) is not None else 2 * KILL
             for r in rs]
        wbest.append(min(w))
        wmean.append(float(np.mean(w)))
        spb += [r["ttfs"] / r["batches"] for r in rs if ttfs_of(r) is not None and r["batches"]]
    return dict(n=len(runs), reps=max(len(rs) for rs in runs.values()), any=any_solved, all=all_solved,
                best=float(np.mean(best)), mean=float(np.mean(mean)), wbest=float(np.mean(wbest)),
                wmean=float(np.mean(wmean)), spb=float(np.median(spb)) if spb else float("nan"),
                per_inst=per_inst_mean)


def size_of(inst: str) -> str:
    m = re.search(r"/(\d+)/[^/]+$", inst)
    return m.group(1) if m else "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("harvest")
    ap.add_argument("--ref", default="")
    ap.add_argument("--paper", default="", help="paper_seeded harvest: random-seed AFSAT and FFSAT reference rows")
    ap.add_argument("--bootstrap", type=int, default=0, help="resamples for paired CIs against fista (0: none)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    arms: dict[str, dict[str, dict]] = defaultdict(dict)  # family -> label -> summary
    for f in sorted(glob.glob(os.path.join(args.harvest, "afsat_*_pgd_*.txt"))):
        if f.endswith(".pbs.txt"):
            continue
        m = re.match(r"afsat_(card|ple)_pgd_(.+)_\d{6}_\d{6}\.txt$", os.path.basename(f))
        if m:
            arms[m.group(1)][m.group(2)] = summarise(load(f))
    ref_sets = []
    if args.ref:
        ref_sets.append((args.ref, {
            "card": [("r7 AFSAT", "afsat_card_r7_b64_rw_"), ("r7 FFSAT", "ogsat_card_r7_")],
            "ple": [("r7 AFSAT", "afsat_ple_r7_b4096_norw_"), ("r7 FFSAT", "ogsat_ple_r7_")]}))
    if args.paper:
        ref_sets.append((args.paper, {
            "card": [("AFSAT rand", "afsat_card_seeded_b64_rw_"), ("FFSAT rand", "ogsat_card_seeded_")],
            "ple": [("AFSAT rand", "afsat_ple_seeded_b4096_norw_"), ("FFSAT rand", "ogsat_ple_seeded_")]}))
    for root, refs in ref_sets:
        for fam, items in refs.items():
            for label, prefix in items:
                hits = [f for f in glob.glob(os.path.join(root, prefix + "*.txt")) if not f.endswith(".pbs.txt")]
                if hits:
                    arms[fam][label] = summarise(load(hits[0]))
    order = ["fista", "fista_proj", "spg", "fista_nmbb", "fista_spg", "pg", "fista_bb", "r7 AFSAT", "r7 FFSAT",
             "AFSAT rand", "FFSAT rand"]
    for fam in ("card", "ple"):
        rows = arms.get(fam, {})
        if not rows:
            continue
        base = rows.get("fista", {}).get("per_inst", {})
        print(f"\n== {fam}: timeout {TIMEOUT:.0f} s, PAR-2 counts an unsolved run at {2 * TIMEOUT:.0f} s")
        print(f"{'rule':12s} {'inst':>4s} {'reps':>4s} {'solved any/all':>15s} {'PAR-2 best':>10s} {'PAR-2 mean':>10s} "
              f"{'wall best':>9s} {'wall mean':>9s} {'s/batch':>8s} {'vs fista +/-':>13s}")
        for label in [x for x in order if x in rows]:
            s = rows[label]
            win = lose = 0
            for inst, m in s["per_inst"].items():
                b = base.get(inst)
                if b is None or label == "fista":
                    continue
                if m < 0.99 * b:
                    win += 1
                elif m > 1.01 * b:
                    lose += 1
            vs = "" if label == "fista" or not base else f"{win:>5d}/{lose:<5d}"
            print(f"{label:12s} {s['n']:4d} {s['reps']:4d} {s['any']:7d}/{s['all']:<7d} {s['best']:10.2f} "
                  f"{s['mean']:10.2f} {s['wbest']:9.2f} {s['wmean']:9.2f} {s['spb']:8.3f} {vs:>13s}")
        sizes = sorted({size_of(i) for s in rows.values() for i in s["per_inst"]}, key=lambda z: int(z) if z.isdigit() else 0)
        print(f"\n   PAR-2 (mean over repetitions) by instance size")
        print(f"{'rule':12s} " + " ".join(f"{('n=' + z):>8s}" for z in sizes))
        for label in [x for x in order if x in rows]:
            s = rows[label]
            cells = []
            for z in sizes:
                v = [m for i, m in s["per_inst"].items() if size_of(i) == z]
                cells.append(f"{np.mean(v):8.2f}" if v else f"{'-':>8s}")
            print(f"{label:12s} " + " ".join(cells))
    if args.bootstrap:
        paired_bootstrap(arms, args.bootstrap, args.seed)


def paired_bootstrap(arms: dict[str, dict[str, dict]], resamples: int, seed: int) -> None:
    """Rule minus fista, per instance, in the mean over repetitions: mean and bootstrap 95% CI over instances."""
    rng = np.random.default_rng(seed)
    rules = [r for r in ("fista_proj", "spg", "fista_nmbb", "fista_spg", "pg", "fista_bb")]
    print(f"\n== paired differences against fista (s): mean over instances, bootstrap 95% CI, {resamples} resamples")
    for fam in ("ple", "card"):
        rows = arms.get(fam, {})
        if "fista" not in rows:
            continue
        base = rows["fista"]["per_inst"]
        keys = sorted(base)
        for r in [x for x in rules if x in rows]:
            a = rows[r]["per_inst"]
            for z in ["all"] + sorted({size_of(k) for k in keys}, key=int):
                ks = [k for k in keys if z == "all" or size_of(k) == z]
                d = np.array([a[k] - base[k] for k in ks])
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(resamples)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                if z == "all" or fam == "ple":
                    print(f"{fam} {r:10s} n={z:>3s}: {r} - fista = {d.mean():+7.2f} s  (95% CI {lo:+.2f} to {hi:+.2f})")


if __name__ == "__main__":
    main()
