"""Compare benchmark runs on per-instance time to first solution: best and mean over repetitions, PAR-2, cactus plot.

Inputs (any mix, each becomes one or more series):
  summary.txt        a grep of run stdout files (INPUT_FILE=, REP=, X-TTFS lines), e.g.
                         grep -h "^REP=\\|X-TTFS\\|INPUT_FILE=" <run dirs>/stdout/* > summary.txt
                     filtered with --family (substring of the instance path); one series
  collected_*.json   experiment_manager.py collect output; one series per experiment_name (filter with --match)
  preprint_*.json    the preprint plotting arrays [key, label, ranks, sorted best TTFS]; best only, no mean

Per instance, "best" is the minimum TTFS over repetitions (as the preprint arrays were built) and "mean" the mean
over repetitions with an unsolved repetition counted at the PAR-2 penalty (2 x timeout). PAR-2 over instances
follows the preprint legend: unsolved instances cost twice the timeout.

    python benchmarking/aaai_rerun_report.py gadi_res/aaai_rerun_summary.txt gadi_res/preprint_ple_results.json \\
        --family Parity --plot ple.png
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def par2(total_exps, results, timeout):
    valid = [r for r in results if r < timeout]
    timed_out = total_exps - len(valid)
    return (sum(valid) + 2 * timed_out * timeout) / total_exps, timed_out


def per_instance(reps_by_instance, n_reps, timeout):
    """(best, mean) per instance from {instance: [TTFS of solved repetitions]}."""
    best, mean = [], []
    for times in reps_by_instance.values():
        best.append(min(times) if times else np.inf)
        padded = list(times) + [2 * timeout] * max(n_reps - len(times), 0)
        mean.append(float(np.mean(padded)) if padded else np.inf)
    return best, mean


def read_summary(path, family):
    reps = defaultdict(list)
    n_rep, current = 1, None
    with open(path) as fh:
        for line in fh:
            if line.startswith("INPUT_FILE="):
                current = line.split("=", 1)[1].strip()
                current = current if (not family or family in current) else None
                if current:
                    reps.setdefault(current, [])
            elif current and line.startswith("REP="):
                n_rep = max(n_rep, int(line[4:].split("/")[1]))
            elif current and "X-TTFS" in line:
                reps[current].append(float(line.split("X-TTFS")[1]))
    return {Path(path).stem: (reps, n_rep)}


def read_collected(path, match):
    import pandas as pd

    data = pd.read_json(path)
    series = defaultdict(dict)
    n_reps = defaultdict(int)
    for i, row in data.iterrows():
        name = row.experiment_name
        if match and match not in name:
            continue
        times = [float(r["metrics"]["X-TTFS"]) for r in row.repetitions if "X-TTFS" in r["metrics"]]
        key = row.get("input_file", i) if hasattr(row, "get") else i
        series[name][key] = times
        n_reps[name] = max(n_reps[name], len(row.repetitions))
    return {name: (reps, n_reps[name]) for name, reps in series.items()}


def describe(label, times, total, timeout):
    p, to = par2(total, times, timeout)
    t = np.sort(np.asarray([x for x in times if x < timeout]))
    q = np.percentile(t, [50, 90, 99]) if len(t) else [np.nan] * 3
    print(f"{label:46s} solved {len(t):4d}/{total}  PAR-2 {p:7.3f} ({to} timeout)  "
          f"median {q[0]:7.3f}  p90 {q[1]:7.3f}  p99 {q[2]:7.3f}  max {t[-1] if len(t) else np.nan:8.3f}")
    return np.sort(np.asarray(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--family", default="", help="summary.txt: substring of instance paths to keep")
    ap.add_argument("--match", default="", help="collected json: substring of experiment names to keep")
    ap.add_argument("--total", type=int, default=500)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--plot", default="", help="write a cactus plot (instances solved vs time) to this file")
    args = ap.parse_args()

    curves = []  # (label, sorted times, dashed)
    for path in args.inputs:
        if path.endswith(".txt"):
            series = read_summary(path, args.family)
        else:
            with open(path) as fh:
                head = json.load(fh)
            if isinstance(head, list) and head and isinstance(head[0], list):  # preprint arrays
                for _key, label, _ranks, times in head:
                    curves.append((f"preprint {label} (best)", describe(f"preprint {label} (best)", times,
                                                                       args.total, args.timeout), False))
                continue
            series = read_collected(path, args.match)
        for name, (reps, n_rep) in series.items():
            best, mean = per_instance(reps, n_rep, args.timeout)
            curves.append((f"{name} (best of {n_rep})", describe(f"{name} (best of {n_rep})", best, args.total,
                                                                 args.timeout), False))
            curves.append((f"{name} (mean of {n_rep})", describe(f"{name} (mean of {n_rep})", mean, args.total,
                                                                 args.timeout), True))
            if path.endswith(".txt"):
                by_size = defaultdict(list)
                for inst, b in zip(reps, best):
                    m = re.search(r"/(\d+)/[^/]+$", str(inst))
                    by_size[int(m.group(1)) if m else -1].append(b)
                for n in sorted(by_size):
                    t = np.asarray(by_size[n])
                    ok = t[np.isfinite(t)]
                    print(f"    n={n:4d}  {len(ok):3d}/{len(t)} solved (best)  mean {ok.mean():8.3f}  max {ok.max():8.3f}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label, t, dashed in curves:
            t = t[t < args.timeout]
            p, to = par2(args.total, list(t), args.timeout)
            ax.plot(np.arange(1, len(t) + 1), t, "--" if dashed else "-",
                    label=f"{label} ({p:.2f}{f', {to} timeout' if to else ''})")
        ax.set_yscale("log")
        ax.set_xlabel("instances solved")
        ax.set_ylabel("time to first solution (s)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"plot written to {args.plot}")


if __name__ == "__main__":
    main()
