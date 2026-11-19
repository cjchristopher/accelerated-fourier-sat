#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Upper bound on what continuous batching could recover in the outer descent loop, from existing run logs.

Usage:
    python benchmarking/iter_ratio_report.py <run dir>/stdout/* [...]

With the descent loop rolled under vmap, a batch runs until its slowest point finishes, so its cost in iterations is
the batch maximum, while the work actually needed is the batch mean. For every run (an ab_bench.sh REP, or a whole
afsat.py run) this splits X-RAWITER into batches and reports:

    batches        number of complete batches in the run
    mean           mean iterations per descent
    max            mean over batches of the per-batch maximum
    max/mean       the outer-loop bound: iterations paid per iteration needed. Continuous batching (refilling finished
                   slots) could at best recover this factor in the outer loop; the line search inside each iteration
                   still pays for the batch's worst point, so the realised gain is smaller.
    at limit       share of descents that reached the iteration limit (the largest value seen)

Batch size is read from the REP label (batch=...) or from X-PPBATCH. With fuzzing on, per-descent lists include
fuzzed re-runs and the split is not meaningful.
"""
from __future__ import annotations

import os
import sys

import numpy as np


def runs(path: str):
    """(input file, label, batch, iterations) per run, streamed from one stdout file."""
    name, label, batch, iters = "", None, None, None

    def flush():
        if iters is not None and iters.size:
            return name, label or "-", batch, iters
        return None

    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("INPUT_FILE=") or line.startswith("REP="):
                out = flush()
                if out:
                    yield out
                if line.startswith("INPUT_FILE="):
                    name, label, batch, iters = line.split("=", 1)[1].strip(), None, None, None
                else:
                    label, iters = line.split("=", 1)[1].strip(), None
                    fields = dict(kv.split("=", 1) for kv in label.split(",") if "=" in kv)
                    batch = int(fields["batch"]) if "batch" in fields else None
            elif "X-PPBATCH " in line and batch is None:
                batch = int(line.split("X-PPBATCH", 1)[1].split()[0])
            elif "X-RAWITER " in line:
                text = line.split("X-RAWITER", 1)[1].strip().strip("[]")
                iters = np.fromstring(text, sep=",")
    out = flush()
    if out:
        yield out


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    print(f"{'instance':36} {'run':40} {'batch':>6} {'batches':>7} {'mean':>6} {'max':>6} {'max/mean':>8} {'at limit':>8}")
    for path in sys.argv[1:]:
        for name, label, batch, iters in runs(path):
            if not batch:
                continue
            n = iters.size // batch
            if n == 0:
                continue
            per = iters[: n * batch].reshape(n, batch)
            mean, mx = per.mean(), per.max(axis=1).mean()
            limit = iters.max()
            print(f"{os.path.basename(name)[:36]:36} {label[:40]:40} {batch:6d} {n:7d} {mean:6.1f} {mx:6.1f} "
                  f"{mx / mean:8.2f} {100 * np.mean(iters >= limit):7.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
