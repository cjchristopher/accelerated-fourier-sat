#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Summarise benchmarking/ncu_sweep.sh output: one row per (instance, batch), counters aggregated over the evaluation's kernels.

Usage:
    python benchmarking/ncu_report.py <dir or csv files> [...]

Each CSV holds one row per kernel launched in one batched evaluation. Percentages are averaged with kernel time as
the weight, so the long kernels dominate as they dominate the evaluation. Also reports the kernel count, total kernel
time, time per point, and the share of time in kernels that fill less than one wave of the device
(launch__waves_per_multiprocessor < 1): those are under-occupied by construction.
"""
from __future__ import annotations

import csv
import glob
import io
import os
import re
import sys
from collections import defaultdict

PCT = {
    "occ": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "occ_max": "sm__maximum_warps_per_active_cycle_pct",
    "sm": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2hit": "lts__t_sector_hit_rate.pct",
    "l1hit": "l1tex__t_sector_hit_rate.pct",
    "fp64": "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active",
}
TIME = "gpu__time_duration.sum"
WAVES = "launch__waves_per_multiprocessor"


def num(text) -> float:
    try:
        return float(str(text).replace(",", ""))
    except ValueError:
        return float("nan")


def read(path: str) -> list[dict]:
    """Kernel rows of one ncu --csv --page raw file (ncu prints log lines before the CSV)."""
    text = open(path, errors="replace").read()
    start = text.find('"ID"')
    if start < 0:
        return []
    rows = list(csv.DictReader(io.StringIO(text[start:])))
    return [r for r in rows if r.get("Kernel Name") and r.get(TIME) not in (None, "", "nsecond", "usecond", "msecond")]


def time_ns(row: dict, unit: str) -> float:
    scale = {"nsecond": 1.0, "usecond": 1e3, "msecond": 1e6, "second": 1e9}.get(unit, 1.0)
    return num(row[TIME]) * scale


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    paths = []
    for a in sys.argv[1:]:
        paths += sorted(glob.glob(os.path.join(a, "*.csv"))) if os.path.isdir(a) else [a]
    table = defaultdict(dict)
    for p in paths:
        m = re.match(r"(.+)\.B(\d+)\.csv$", os.path.basename(p))
        if not m:
            continue
        text = open(p, errors="replace").read()
        start = text.find('"ID"')
        if start < 0:
            continue
        reader = list(csv.reader(io.StringIO(text[start:])))
        header, units = reader[0], reader[1] if len(reader) > 1 else []
        unit = dict(zip(header, units)).get(TIME, "nsecond")
        rows = read(p)
        if not rows:
            continue
        t = [time_ns(r, unit) for r in rows]
        total = sum(t)
        agg = {k: sum(w * num(r.get(c, "nan")) for w, r in zip(t, rows)) / total for k, c in PCT.items()}
        under = sum(w for w, r in zip(t, rows) if num(r.get(WAVES, "nan")) < 1) / total
        table[m.group(1)][int(m.group(2))] = (len(rows), total / 1e3, agg, under)
    cols = ["occ", "occ_max", "sm", "dram", "l2hit", "l1hit", "fp64"]
    print(f"{'instance':36} {'batch':>6} {'kernels':>7} {'time us':>9} {'us/pt':>8} "
          + " ".join(f"{c:>7}" for c in cols) + f" {'<1 wave':>8}")
    for name in sorted(table):
        for b in sorted(table[name]):
            k, us, agg, under = table[name][b]
            print(f"{name[:36]:36} {b:6d} {k:7d} {us:9.1f} {us / b:8.2f} "
                  + " ".join(f"{agg[c]:7.1f}" for c in cols) + f" {100 * under:7.1f}%")
    print("\npercent columns are kernel-time-weighted means: occ = achieved occupancy, occ_max = theoretical, "
          "sm/dram = utilisation of peak, l2hit/l1hit = hit rates, fp64 = fp64 pipe; '<1 wave' = share of kernel "
          "time in launches smaller than one wave of the device")
    return 0


if __name__ == "__main__":
    sys.exit(main())
