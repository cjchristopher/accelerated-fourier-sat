#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""Spread figures for the final report: AFSAT against FastFourierSAT, with the variation across seeds.

    python benchmarking/report_spread_figs.py <repo root> <rerun7 harvest dir> <output dir>

Per benchmark family, at matching settings (cardinality: batch 64 with reweighting; PLE: batch 4096 without):
  - current AFSAT and FastFourierSAT, random seeds (gadi_res/paper_seeded_harvest), solid;
  - FastFourierSAT, fixed seed, from rerun 7 (compilation outside the timer, as in the random-seed runs), dashed in
    a darker shade of its colour;
  - the preprint AFSAT, fixed seed, from rerun 6 (the only rerun of that version), faded and dotted: its timer
    includes about 1 s of first-use compilation per run, so it is shown for reference only (marked * in the legend).
Each line is the per-instance mean over repetitions, instances sorted by it; the band spans the fastest to the
slowest repetition. A solution reported after the time limit counts as unsolved (PAR-2), as in the report's tables.
"""
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
root, r7, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root / "benchmarking"))
import aaai_rerun_figs as F  # noqa: E402

seeded = root / "gadi_res" / "paper_seeded_harvest"
r6 = root / "gadi_res" / "rerun6_harvest2"
SETTINGS = {"card": ("b64_rw", "b64_rw"), "ple": ("b4096_norw", "b4096_norw")}
FF_DARK = "#156b15"   # a darker shade of FastFourierSAT's green (C2) for its fixed-seed run
PREPRINT = "#8c6fa8"  # muted purple, drawn faded: context only, timed differently


def table(fam):
    """(directory, file prefix, label, colour, dashed) for the series drawn by spread_figure."""
    s = SETTINGS[fam][0]
    return [
        (seeded, f"afsat_{fam}_seeded_{s}", "AFSAT (random seeds)", "C3", False),
        (seeded, f"ogsat_{fam}_seeded", "FastFourierSAT (random seeds)", "C2", False),
        (r7, f"ogsat_{fam}_r7", "FastFourierSAT (fixed seed)", FF_DARK, True),
    ]


def load_one(d, fam, prefix, label, colour):
    s = F.load(d, fam, series=[(prefix, label, True, colour)], verbose=False)[0]
    s.runs = [[t for t in r if t < F.TIMEOUT] for r in s.runs]
    print(f"{fam:4s} {label:34s} PAR-2 mean {s.mean().mean():.2f}  unsolved runs {sum(s.done) - sum(map(len, s.runs))}")
    return s


out.mkdir(parents=True, exist_ok=True)
F.FIG_W, F.FIG_H = 4.8, 3.9
for fam in ("card", "ple"):
    series, dashed = [], []
    for d, prefix, label, colour, dash in table(fam):
        series.append(load_one(d, fam, prefix, label, colour))
        dashed.append(dash)
    pre = load_one(r6, fam, f"afsat_preprint_{fam}_r6_{SETTINGS[fam][0]}", "AFSAT preprint (fixed seed)", PREPRINT)
    fig = F.spread_figure(series, fam, center="mean")
    ax = fig.axes[0]
    for t in list(ax.texts):
        t.remove()
    for line, dash in zip(ax.lines, dashed):  # one line per series, in series order
        if dash:
            line.set_linestyle((0, (4, 2)))
    # The preprint, faded: per-instance mean as a thin dotted line, and a faint fastest-slowest band, no dots.
    c = pre.mean()
    order = F.np.argsort(c, kind="stable")
    x = F.np.arange(1, pre.n_inst + 1)
    lo = F.np.array([min(pre.runs[i]) if pre.runs[i] else F.TIMEOUT for i in order])
    hi = F.np.array([F.TIMEOUT if len(pre.runs[i]) < pre.done[i] else max(pre.runs[i]) for i in order])
    ax.fill_between(x, lo, hi, color=PREPRINT, alpha=0.08, lw=0, zorder=0)
    (pline,) = ax.plot(x, c[order], ":", color=PREPRINT, lw=1.6, alpha=0.6, zorder=1)
    handles = ax.lines[:len(series)] + [pline]
    labels = [f"{s.label}: {s.mean().mean():.2f} s" for s in series] + \
             [f"{pre.label}: {pre.mean().mean():.2f} s*"]
    ax.legend(handles, labels, fontsize=8.5, loc="upper left", framealpha=0.9,
              title="PAR-2 of the per-instance mean", title_fontsize=8.5)
    ax.set_title(F.TITLES[fam].replace("w/Error", "with Error"), fontsize=13)
    for e in ("pdf", "png"):
        fig.savefig(out / f"afsat_{fam}_spread.{e}", dpi=300)
    F.plt.close("all")
print(f"figures in {out}")
