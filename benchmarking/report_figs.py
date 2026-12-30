"""Figures for the engineering report, preprint style.

    python benchmarking/report_figs.py --out <output dir>

Per family, like-for-like reweighting (cardinality: on, PLE: off, as FastFourierSAT's solvers do), fixed batch sizes
64 / 4096, best of 5 repetitions per instance:
  <fam>_ttfs.pdf  time to first solution, round 7: current AFSAT against FastFourierSAT. The preprint AFSAT is not
                  included: its round-6 times count about a second of first-use compilation that round 7 removed.
  <fam>_wall.pdf  wall time, process start to exit: current AFSAT (round 7), the preprint AFSAT (round 6) and
                  FastFourierSAT (round 7). Wall time counts everything a run does, so it compares across the two
                  rounds (same V100 nodes and JAX 0.11.2 environment).
"""
import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import aaai_rerun_figs as F  # noqa: E402

R6, R7 = "gadi_res/rerun6_harvest2", "gadi_res/rerun7/rerun7_harvest"


def series(fam, metric):
    fixed = {"card": "64", "ple": "4096"}[fam]
    rw = "rw" if F.FF_REWEIGHT[fam] else "norw"
    tag = ", reweighting" if F.FF_REWEIGHT[fam] else ", no reweighting"
    out = F.load(R7, fam, series=[(f"afsat_{fam}_r7_b{fixed}_{rw}", f"AFSAT, current ({fixed} batch{tag})", True,
                                   "C3")], metric=metric)
    if metric == "wall":
        out += F.load(R6, fam, series=[(f"afsat_preprint_{fam}_r6_b{fixed}_{rw}",
                                        f"AFSAT, preprint ({fixed} batch{tag})", True, "C0")], metric=metric)
    out += F.load(R7, fam, series=[(f"ogsat_{fam}_r7", f"FastFourierSAT ({fixed} batch{tag})", True, "C2")],
                  metric=metric)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory the figures are written to")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for fam in ("card", "ple"):
        for metric in ("ttfs", "wall"):
            F.preprint_figure(series(fam, metric), fam, metric=metric,
                              save=[out / f"{fam}_{metric}.{e}" for e in ("pdf", "png")])
            plt.close("all")
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
