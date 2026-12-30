"""Benchmark figures for the 5-repetition rerun: the preprint's cactus style, and a per-instance spread plot.

Used by aaai27_rerun_figures.ipynb (one cell per figure, with the layout knobs exposed), or from the command line to
render every figure with default settings:

    python benchmarking/aaai_rerun_figs.py gadi_res/rerun5 --out gadi_res/rerun5/figs [--drop-first ogsat_preprint_card5 ...]
    python benchmarking/aaai_rerun_figs.py gadi_res/rerun6_harvest2 --round 6 [--metric wall] --out gadi_res/rerun6_harvest2/figs

Data: one harvested .txt per experiment directory (INPUT_FILE=, REP=, X-TTFS lines; see aaai_rerun_report.py). A
repetition with no X-TTFS line is unsolved. --drop-first discards repetition 1 of the named series (a warm-up
repetition, e.g. FastFourierSAT's, whose timer includes JIT compilation when its compilation cache is cold).

Two styles:
  preprint_figure   aaai27_analysis.ipynb's figures: per instance the best time over the repetitions, sorted, PAR-2
                    in the legend in the notebook's format, a zoomed inset over the last instances.
  spread_figure     per instance the mean (or median) over repetitions as the line, instances sorted by it; a band
                    from the fastest to the slowest repetition; each repetition as a faint dot. An unsolved
                    repetition counts as 2 x timeout in the mean (PAR-2 accounting) and as unsolved in the median,
                    and is drawn at the timeout.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401  (mpl.ticker)
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

TOTAL, TIMEOUT = 500, 180.0
FIG_W, FIG_H = 6.3, 4.5
LABEL_FS, TICK_FS, LEGEND_FS, TITLE_FS = 14.5, 12.5, 11.5, 15

# (file-name prefix, legend label, fixed batch?, colour). The preprint's three series keep their colours (C0-C2).
SERIES = {
    "card": [
        ("afsat_card_r5_batch64", "AFSAT (64 batch)", True, "C3"),
        ("afsat_card_r5_batch-1", "AFSAT (max-through batch)", False, "C4"),
        ("afsat_preprint_card5_batch64", "AFSAT preprint (64 batch)", True, "C0"),
        ("afsat_preprint_card5_batch-1", "AFSAT preprint (max-through batch)", False, "C1"),
        ("ogsat_preprint_card5", "FastFourierSAT (64 batch)", True, "C2"),
    ],
    "ple": [
        ("afsat_ple_r5_batch4096", "AFSAT (4096 batch)", True, "C3"),
        ("afsat_ple_r5_batch-1", "AFSAT (max-through batch)", False, "C4"),
        ("afsat_preprint_ple5_batch4096", "AFSAT preprint (4096 batch)", True, "C0"),
        ("afsat_preprint_ple5_batch-1", "AFSAT preprint (max-through batch)", False, "C1"),
        ("ogsat_preprint_ple5", "FastFourierSAT (4096 batch)", True, "C2"),
    ],
}

# Round 6 (gadi_res/rerun6_harvest2): every AFSAT arm with reweighting on (rw, the preprint's setting) and off
# (norw); FastFourierSAT runs its own fixed policy (cardinality reweights, PLE does not), so it appears in both sets.
def series6(fam, reweight=True):
    rw = "rw" if reweight else "norw"
    fixed = {"card": "64", "ple": "4096"}[fam]
    tag = "" if reweight else ", no reweighting"
    return [
        (f"afsat_{fam}_r6_b{fixed}_{rw}", f"AFSAT ({fixed} batch{tag})", True, "C3"),
        (f"afsat_{fam}_r6_bmax_{rw}", f"AFSAT (max-through batch{tag})", False, "C4"),
        (f"afsat_preprint_{fam}_r6_b{fixed}_{rw}", f"AFSAT preprint ({fixed} batch{tag})", True, "C0"),
        (f"afsat_preprint_{fam}_r6_bmax_{rw}", f"AFSAT preprint (max-through batch{tag})", False, "C1"),
        (f"ogsat_{fam}_r6", f"FastFourierSAT ({fixed} batch)", True, "C2"),
    ]


# FastFourierSAT's fixed reweighting policy: its cardinality solver reweights clauses, its PLE solver does not.
FF_REWEIGHT = {"card": True, "ple": False}


# Round 7 (group aaai_rerun7): AFSAT's production loop against FastFourierSAT with the matching warm-up. By default
# AFSAT's reweighting setting matches FastFourierSAT's for the family, the like-for-like comparison; `reweight`
# selects the other AFSAT arm. Every label states its reweighting.
def series7(fam, reweight=None):
    reweight = FF_REWEIGHT[fam] if reweight is None else reweight
    fixed = {"card": "64", "ple": "4096"}[fam]
    tag = ", reweighting" if reweight else ", no reweighting"
    rw = "rw" if reweight else "norw"
    ff_tag = ", reweighting" if FF_REWEIGHT[fam] else ", no reweighting"
    return [
        (f"afsat_{fam}_r7_b{fixed}_{rw}", f"AFSAT ({fixed} batch{tag})", True, "C3"),
        (f"afsat_{fam}_r7_bmax_{rw}", f"AFSAT (max-through batch{tag})", False, "C4"),
        (f"ogsat_{fam}_r7", f"FastFourierSAT ({fixed} batch{ff_tag})", True, "C2"),
    ]


TITLES = {"card": "Random Cardinality Benchmark", "ple": "Parity Learning w/Error Benchmark"}
# y-axis label per metric (see _read): the solver's own time to first solution, or the run's end-to-end wall time.
YLABELS = {"ttfs": "Time to First Solution (s)", "wall": "Wall Time, Process Start to Exit (s)"}
PATH_KEY = {"card": "Cardinality", "ple": "Parity"}


# ── Data ────────────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Series:
    label: str
    fixed: bool
    colour: str
    runs: list  # per instance, the times of its solved repetitions
    done: list  # per instance, how many repetitions have finished (solved or not)
    n_rep: int  # repetitions per instance in the experiment (after any dropped warm-up repetition)

    @property
    def n_inst(self):
        return len(self.runs)

    @property
    def marker(self):
        return "o" if self.fixed else "x"

    def best(self):
        return np.array([min(r) if r else np.inf for r in self.runs])

    def mean(self, timeout=TIMEOUT):
        """Mean over finished repetitions, an unsolved one counted at 2 x timeout (PAR-2 accounting)."""
        return np.array([np.mean(r + [2 * timeout] * (d - len(r))) for r, d in zip(self.runs, self.done)])

    def median(self):
        """Median over finished repetitions, an unsolved one counted as never finishing."""
        return np.array([np.median(r + [np.inf] * (d - len(r))) for r, d in zip(self.runs, self.done)])


FINISHED_EXITS = ("0", "124")  # normal exit, or killed by the harness time limit (benchmarking/timed_run.sh): unsolved


def _read(path, key, skip, metric="ttfs"):
    """Per instance: solved times and the number of finished repetitions, repetitions <= `skip` discarded.

    metric "ttfs" is the solver's own time to first solution (X-TTFS; W-TTFS for a solve during warm-up); "wall" is
    the run's end-to-end wall time (REP_WALL: process start to exit) for the runs that solved.
    A repetition has finished when its REP_EXIT_CODE line is present (harvests that include it) with code 0 or 124;
    a run with any other code failed to start (e.g. a resubmission's failed attempt in the same folder) and is
    ignored. Harvests without exit codes count every REP= line as finished. Instances with no finished repetition
    (still queued or running) are dropped."""
    times, ended, started, cur, rep, n_rep = {}, {}, {}, None, None, 1
    t_run = w_run = None
    text = Path(path).read_text()
    with_exits = "REP_EXIT_CODE" in text
    if metric == "wall" and "REP_WALL=" not in text:
        raise ValueError(f"{path}: no REP_WALL lines, so no wall-time metric")
    for line in text.splitlines():
        if line.startswith("INPUT_FILE="):
            cur = line.split("=", 1)[1].strip()
            cur = cur if key in cur else None
            if cur:
                times.setdefault(cur, {}), ended.setdefault(cur, set()), started.setdefault(cur, set())
        elif cur and line.startswith("REP="):
            a, b = line[4:].strip().split("/")
            rep, n_rep = int(a), max(n_rep, int(b))
            started[cur].add(rep)
            t_run = w_run = None
        elif cur and line.startswith("REP_WALL="):
            w_run = float(line.split("=", 1)[1])
        elif cur and line.startswith("REP_EXIT_CODE"):
            if line.split("=", 1)[1].strip() in FINISHED_EXITS:
                ended[cur].add(rep)
                if t_run is not None:
                    times[cur][rep] = w_run if metric == "wall" else t_run
            t_run = w_run = None
        elif cur and ("X-TTFS" in line or "W-TTFS" in line):
            t_run = float(line.split("TTFS")[1])
            if not with_exits:
                times[cur][rep] = t_run
    runs, done = [], []
    for inst in times:
        fin = {r for r in (ended[inst] if with_exits else started[inst]) | set(times[inst]) if r > skip}
        if fin:
            runs.append([t for r, t in sorted(times[inst].items()) if r > skip])
            done.append(len(fin))
    return runs, done, n_rep - skip


def load(directory, fam, drop_first=(), series=None, verbose=True, metric="ttfs"):
    """The family's series found in `directory` (latest file per prefix), in SERIES order. metric: "ttfs" (the
    solver's time to first solution) or "wall" (end-to-end wall time of the solved runs; round 6 on)."""
    out = []
    for prefix, label, fixed, colour in series or SERIES[fam]:
        files = sorted(Path(directory).glob(f"{prefix}_[0-9]*.txt"))
        files = [f for f in files if not f.name.endswith(".pbs.txt")]
        if not files:
            if verbose:
                print(f"missing: {prefix}")
            continue
        runs, done, n_rep = _read(files[-1], PATH_KEY[fam], 1 if prefix in drop_first else 0, metric)
        out.append(Series(label, fixed, colour, runs, done, n_rep))
    if verbose:
        for s in out:
            b, m = s.best(), s.mean()
            print(f"{TITLES[fam]:34s} {s.label:36s} {s.n_inst:3d} inst x {s.n_rep} reps  "
                  f"PAR-2 best {par2_str(b, s.n_inst)}  mean {np.mean(m):.2f}  median {par2_str(s.median(), s.n_inst)}")
    return out


def par2(values, n=None, timeout=TIMEOUT):
    values = np.asarray(values, dtype=float)
    n = len(values) if n is None else n
    valid = values[values < timeout]
    timed_out = n - len(valid)
    return (valid.sum() + 2 * timed_out * timeout) / n, timed_out


def par2_str(values, n=None, timeout=TIMEOUT):
    """The preprint notebook's format: '1.23' or '1.23 (2 timeout)'."""
    p, to = par2(values, n, timeout)
    return f"{round(p, 2)}" + (f" ({to} timeout)" if to else "")


# ── Axis helpers ────────────────────────────────────────────────────────────────────────────────────────────────────

def style_y(ax, yscale, ylim, yticks=None, minor_labels=(), minor_fs=8, steps=None):
    """Linear or log10 y axis. Log: plain-number labels, ticks at `yticks` (default: 1-2-5 on ranges under 2.5
    decades, else decades; `steps=(1,)` forces decades), 2-9 minor ticks, and the values in `minor_labels` (e.g.
    (120, 150)) labelled as minor ticks in a smaller font."""
    if yscale == "log":
        ax.set_yscale("log", base=10)
    ax.set_ylim(*ylim)
    lo, hi = ax.get_ylim()
    plain = mpl.ticker.FuncFormatter(lambda y, _: f"{y:.6f}".rstrip("0").rstrip("."))
    if yscale == "log":
        steps = steps or ((1,) if np.log10(hi / lo) > 2.5 else (1, 2, 5))  # 1-2-5 on short ranges
        major = list(yticks) if yticks is not None else \
            [m * 10.0 ** d for d in range(-3, 4) for m in steps if lo <= m * 10.0 ** d <= hi]
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(major))
        ax.yaxis.set_major_formatter(plain)
        minor = [s * 10.0 ** d for d in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                 for s in range(2, 10) if lo <= s * 10.0 ** d <= hi]
        minor = sorted(set(minor + [float(v) for v in minor_labels if lo <= v <= hi]) - set(major))
        ax.yaxis.set_minor_locator(mpl.ticker.FixedLocator(minor))
        labelled = {float(v) for v in minor_labels}
        ax.yaxis.set_minor_formatter(mpl.ticker.FuncFormatter(
            lambda y, _: f"{y:g}" if any(abs(y - v) < 1e-9 * max(1, v) for v in labelled) else ""))
        ax.tick_params(axis="y", which="minor", labelsize=minor_fs, pad=2)
    elif yticks is not None:
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(list(yticks)))


def _data_range(ax, xlim=None):
    """y-range of the positive data drawn on `ax` (lines and scatter dots), optionally within an x-window."""
    ys = []
    for line in ax.lines:
        xy = line.get_xydata()
        ys.append(xy if xlim is None else xy[(xy[:, 0] >= xlim[0]) & (xy[:, 0] <= xlim[1])])
    for coll in ax.collections:
        off = coll.get_offsets()
        if len(off):
            off = np.asarray(off)
            ys.append(off if xlim is None else off[(off[:, 0] >= xlim[0]) & (off[:, 0] <= xlim[1])])
    y = np.concatenate([a[:, 1] for a in ys if len(a)]) if ys else np.array([1.0])
    y = y[np.isfinite(y) & (y > 0)]
    return (y.min(), y.max()) if len(y) else (0.1, 1.0)


def style_x(ax):
    ax.set_xlabel("Instances Solved", fontsize=LABEL_FS)
    ax.set_xlim(-5, TOTAL + 5)
    ax.margins(x=0)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.tick_params(axis="x", labelrotation=10)
    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment("right")


def add_inset(ax, draw, *, anchor, size, xlim, yscale, ylim=None, yticks=None, minor_labels=(), connector_alpha=0.5,
              steps=None):
    """A zoomed inset drawn by draw(axins), placed at `anchor` = (x0, y0, w, h) in axes fraction, `size` = (w, h)
    as percentages of that box, showing x in `xlim`; y range from the data in that window unless `ylim` is given."""
    axins = inset_axes(ax, width=size[0], height=size[1], loc="center left", bbox_to_anchor=anchor,
                       bbox_transform=ax.transAxes, borderpad=0.3)
    draw(axins)
    axins.set_xlim(*xlim)
    axins.margins(x=0)
    if ylim is None:
        lo, hi = _data_range(axins, xlim)
        ylim = (lo * 0.9, hi * (1.1 if yscale == "log" else 1.05))
    style_y(axins, yscale, ylim, yticks, minor_labels, minor_fs=7, steps=steps)
    axins.grid(True, which="both", alpha=0.4)
    pp, p1, p2 = mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.5", lw=0.8)
    pp.set_alpha(0.95)
    pp.set_linewidth(1.6)
    p1.set_alpha(connector_alpha)
    p2.set_alpha(connector_alpha)
    return axins


LEGEND_CHARS = 50  # the longest legend label that fits the axes width at LEGEND_FS


def _finish(fig, ax, fam, title, legend_loc, legend_fs, crowded, save, metric="ttfs", legend_title=None):
    """Axis labels, title, grid and legend; `legend_title` states which statistic the curves and PAR-2 values are."""
    ax.set_ylabel(YLABELS[metric], fontsize=LABEL_FS)
    ax.set_title(TITLES[fam] if title is None else title, fontsize=TITLE_FS)
    ax.grid(True, which="both", alpha=0.4)
    if legend_fs is None:
        # Default size, shrunk so the longest label stays inside the axes (else the legend overruns the figure).
        labels = ax.get_legend_handles_labels()[1] + ([legend_title] if legend_title else [])
        longest = max((len(label) for label in labels), default=0)
        legend_fs = min(LEGEND_FS * (0.72 if crowded else 1), LEGEND_FS * LEGEND_CHARS / max(longest, 1))
    ax.legend(fontsize=legend_fs, loc=legend_loc, title=legend_title, title_fontsize=legend_fs)
    if save:
        for path in [save] if isinstance(save, (str, Path)) else save:
            fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0)
    return fig


# ── Figures ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def preprint_figure(series, fam, *, yscale=None, ylim=None, yticks=None, minor_labels=None, legend_loc="upper left",
                    legend_fs=None, inset=True, inset_anchor=None, inset_size=None, inset_xlim=None,
                    inset_ylim=None, inset_yticks=None, inset_yscale=None, inset_minor_labels=None, title=None,
                    save=None, metric="ttfs"):
    """The preprint's cactus figure: per instance the best time over repetitions, sorted.

    Defaults follow aaai27_analysis.ipynb: cardinality linear with the inset centre-right over instances 469-501;
    PLE log10 with the inset at the left over 465-501 and 120/150 labelled. `metric` (the one the series were
    loaded with) sets the y-axis label."""
    log = fam == "ple"
    yscale = yscale or ("log" if log else "linear")
    minor_labels = (120, 150) if minor_labels is None and yscale == "log" else (minor_labels or ())
    crowded = len(series) > 3
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), constrained_layout=True)

    def draw(a, small=False):
        for s in series:
            y = np.sort(s.best()[s.best() < TIMEOUT])
            kw = dict(markersize=3, linewidth=1) if small else {}
            tag = par2_str(s.best(), s.n_inst) + (f", partial {s.n_inst}/{TOTAL}" if s.n_inst < TOTAL else "")
            a.plot(np.arange(1, len(y) + 1), y, marker=s.marker, linestyle="-", color=s.colour,
                   label=None if small else f"{s.label} ({tag})", **kw)

    draw(ax)
    style_x(ax)
    if ylim is None:
        lo, hi = _data_range(ax)
        ylim = (lo * 0.9, hi * (1.2 if yscale == "log" else 1.05))
    style_y(ax, yscale, ylim, yticks, minor_labels, steps=(1,))  # decades, as in the preprint notebook
    if inset:
        if inset_anchor is None:
            inset_anchor = ((0.067, -0.03, 0.9, 0.9) if log else (0.33, -0.02, 0.9, 0.9)) if crowded else \
                ((0.067, 0.11, 0.9, 0.9) if log else (0.33, 0.0, 0.9, 0.9))  # card: below the titled legend
        if inset_size is None:
            inset_size = ("34%", "34%") if crowded else (("40%", "40%") if log else ("45%", "45%"))
        iy = inset_yscale or yscale
        add_inset(ax, lambda a: draw(a, small=True), anchor=inset_anchor, size=inset_size,
                  xlim=inset_xlim or ((465, 501) if log else (469, 501)), yscale=iy, ylim=inset_ylim,
                  yticks=inset_yticks,
                  minor_labels=inset_minor_labels if inset_minor_labels is not None else
                  ((120, 150) if iy == "log" else ()),
                  connector_alpha=0.4 if log else 0.7, steps=(1,))
    n_rep = series[0].n_rep if series else "?"
    return _finish(fig, ax, fam, title, legend_loc, legend_fs, crowded, save, metric,
                   legend_title=f"Per instance: best of {n_rep} runs (PAR-2 in brackets)")


def spread_figure(series, fam, *, center="mean", yscale="log", ylim=None, yticks=None, minor_labels=(),
                  legend_loc="upper left", legend_fs=None, dots=True, dot_alpha=0.18, dot_size=3, band_alpha=0.15,
                  inset=False, inset_anchor=(0.33, 0.04, 0.9, 0.9), inset_size=("38%", "38%"), inset_xlim=(465, 501),
                  inset_ylim=None, inset_yticks=None, inset_yscale=None, title=None, save=None, metric="ttfs"):
    """Per instance: the mean (or median) over repetitions as the line, instances sorted by it; a band from the
    fastest to the slowest repetition; each repetition as a faint dot (unsolved ones at the timeout). `metric` sets
    the y-axis label."""
    crowded = len(series) > 3
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), constrained_layout=True)

    def draw(a, small=False):
        for s in series:
            c = s.mean() if center == "mean" else s.median()
            order = np.argsort(c, kind="stable")
            x = np.arange(1, s.n_inst + 1)
            runs = [s.runs[i] for i in order]
            done = [s.done[i] for i in order]
            lo = np.array([min(r) if r else TIMEOUT for r in runs])
            hi = np.array([TIMEOUT if len(r) < d else max(r) for r, d in zip(runs, done)])
            a.fill_between(x, lo, hi, color=s.colour, alpha=band_alpha, lw=0)
            if dots:
                xs = np.concatenate([[k] * len(r) for k, r in zip(x, runs)] or [[]])
                ys = np.concatenate([r for r in runs] or [[]])
                a.scatter(xs, ys, s=dot_size * (0.6 if small else 1), color=s.colour, alpha=dot_alpha, lw=0)
                miss = [(k, d - len(r)) for k, r, d in zip(x, runs, done) if len(r) < d]
                if miss:
                    a.scatter([k for k, _ in miss], [TIMEOUT] * len(miss), s=dot_size * 4, marker="v",
                              color=s.colour, alpha=min(1, dot_alpha * 3), lw=0)
            cy = c[order]
            shown = cy < TIMEOUT
            stat = (f"mean {np.mean(c):.2f}" if center == "mean" else f"median {par2_str(c, s.n_inst)}")
            label = None if small else (f"{s.label} ({stat}; best {par2_str(s.best(), s.n_inst)}"
                                        + (f"; partial {s.n_inst}/{TOTAL}" if s.n_inst < TOTAL else "") + ")")
            a.plot(x[shown], cy[shown], "-", color=s.colour, lw=1.0 if small else 1.6, label=label)

    draw(ax)
    style_x(ax)
    if ylim is None:
        lo, hi = _data_range(ax)
        ylim = (lo * 0.9, min(hi, TIMEOUT) * (1.25 if yscale == "log" else 1.05))
    style_y(ax, yscale, ylim, yticks, minor_labels)
    if inset:
        add_inset(ax, lambda a: draw(a, small=True), anchor=inset_anchor, size=inset_size, xlim=inset_xlim,
                  yscale=inset_yscale or yscale, ylim=inset_ylim, yticks=inset_yticks)
    ax.text(0.99, 0.01, f"line: {center} of {series[0].n_rep if series else '?'} runs; band: fastest-slowest run",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
    # Labels here are longer than the preprint style's, so the legend is always the smaller size by default.
    n_rep = series[0].n_rep if series else "?"
    return _finish(fig, ax, fam, title, legend_loc, legend_fs or LEGEND_FS * 0.68, crowded, save, metric,
                   legend_title=f"Per instance: {center} of {n_rep} runs (PAR-2 of the {center} and of the best)")


def fixed_only(series):
    return [s for s in series if s.fixed]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--drop-first", nargs="*", default=[])
    ap.add_argument("--center", default="mean", choices=("mean", "median"))
    ap.add_argument("--round", type=int, default=5, choices=(5, 6, 7),
                    help="5: SERIES; 6: series6 as rw and norw sets; 7: series7, AFSAT with FastFourierSAT's "
                         "reweighting setting only (card rw, PLE norw)")
    ap.add_argument("--metric", default="ttfs", choices=("ttfs", "wall"))
    args = ap.parse_args()
    mpl.use("Agg")
    out = Path(args.out or args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for fam in ("card", "ple"):
        if args.round == 7:
            sets = {("rw_" if FF_REWEIGHT[fam] else "norw_"): series7(fam)}
        elif args.round == 6:
            sets = {"rw_": series6(fam, True), "norw_": series6(fam, False)}
        else:
            sets = {"": None}
        for set_tag, table in sets.items():
            series = load(args.dir, fam, drop_first=args.drop_first, series=table, metric=args.metric)
            m = "" if args.metric == "ttfs" else "wall_"
            for which, ss in (("all", series), ("fixed", fixed_only(series))):
                stem = f"{fam}_{set_tag}{m}"
                preprint_figure(ss, fam, metric=args.metric,
                                save=[out / f"{stem}preprint_{which}.{e}" for e in ("pdf", "png")])
                spread_figure(ss, fam, center=args.center, metric=args.metric,
                              save=[out / f"{stem}spread_{which}.{e}" for e in ("pdf", "png")])
                plt.close("all")
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
