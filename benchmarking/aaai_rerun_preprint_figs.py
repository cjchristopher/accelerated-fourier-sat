"""The preprint's benchmark figures (aaai27_analysis.ipynb, cells 9 and 11) redrawn from the 5-repetition rerun.

Same figure size, fonts, markers, axes and insets as the notebook. Per instance the best time to first solution over
the repetitions is plotted, as in the preprint; legends give PAR-2 (500 instances, 180 s) in the notebook's format.
Two versions per family: every series, and only the fixed batch sizes the preprint used (64 cardinality, 4096 PLE).
A series that has not finished every instance is scored over the instances it has and marked "partial".

    python benchmarking/aaai_rerun_preprint_figs.py gadi_res/rerun5 --out gadi_res/rerun5/figs

Series names follow the harvested file names (aaai_rerun_report.py). LABELS sets the legend text; the preprint used
"AnonCLS" for AFSAT.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aaai_rerun_report import per_instance, read_summary  # noqa: E402

TOTAL, TIMEOUT = 500, 180.0
fig_w, fig_h = 6.3, 4.5
LABEL_FS, TICK_FS, LEGEND_FS, TITLE_FS = 14.5, 12.5, 11.5, 15

# (file-name prefix, legend label, fixed batch?, colour). The preprint's three series keep their colours there (C0-C2).
LABELS = {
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
FAMILY = {"card": ("Cardinality", "Random Cardinality Benchmark"), "ple": ("Parity", "Parity Learning w/Error Benchmark")}


def par2(total_exps, results, timeout):
    """The notebook's par2, without its print."""
    valid_res = [res for res in results if res < timeout]
    timed_out = total_exps - len(valid_res)
    return str(round((sum(valid_res) + 2 * timed_out * timeout) / total_exps, 2)) + (
        f" ({timed_out} timeout)" if timed_out else "")


def load(directory, fam):
    path_key = FAMILY[fam][0]
    out = []
    for prefix, label, fixed, colour in LABELS[fam]:
        files = sorted(Path(directory).glob(f"{prefix}_[0-9]*.txt"))
        if not files:
            print(f"missing: {prefix}")
            continue
        (_, (reps, n_rep)), = read_summary(str(files[-1]), path_key).items()
        best, _ = per_instance(reps, n_rep, TIMEOUT)
        best = sorted(t for t in best if t < TIMEOUT)
        n = len(reps)
        tag = f"{par2(n, best, TIMEOUT)}" + (f", partial {n}/{TOTAL}" if n < TOTAL else "")
        out.append((label, fixed, colour, best, tag))
        print(f"{FAMILY[fam][1]:36s} {label:38s} PAR-2 {tag}")
    return out


def tick_setup(ax, mpl, extra_100s, minor_fs):
    """The notebook's log-axis ticks: plain decade labels, 2-9 minor ticks, and 120/150 labelled in the 100s."""
    plain_log_fmt = mpl.ticker.FuncFormatter(
        lambda y, _: f"{y:.6f}".rstrip("0").rstrip(".") if y < 1
        else f"{int(round(y))}" if abs(y - round(y)) < 1e-10 else f"{y:.6f}".rstrip("0").rstrip("."))
    ax.yaxis.set_major_formatter(plain_log_fmt)
    lo, hi = ax.get_ylim()
    major = [t for t in [0.1, 1, 10, 100] if lo <= t <= hi]
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(major))
    minor = []
    for d in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1):
        minor += [s * 10 ** d for s in range(2, 10) if lo <= s * 10 ** d <= hi and s * 10 ** d not in major]
    if extra_100s:
        minor += [float(v) for v in (120, 150) if lo <= v <= hi]
    ax.yaxis.set_minor_locator(mpl.ticker.FixedLocator(sorted(set(minor))))
    ax.yaxis.set_minor_formatter(mpl.ticker.FuncFormatter(
        lambda y, _: str(int(round(y))) if extra_100s and int(round(y)) in (120, 150) and abs(y - round(y)) < 1e-9
        else ""))
    ax.tick_params(axis="y", which="minor", labelsize=minor_fs, pad=2)


def figure(fam, series, out, suffix, plt, mpl):
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

    log = fam == "ple"
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    x_min, x_max = 470, 500
    all_pos, win_pos = [], []
    for label, fixed, colour, best, tag in series:
        y = np.asarray(best, dtype=float)
        ax.plot(range(1, len(y) + 1), y, marker="o" if fixed else "x", linestyle="-", color=colour,
                label=f"{label} ({tag})")
        all_pos += y[y > 0].tolist()
        win_pos += [v for v in y[max(x_min - 1, 0):min(x_max, len(y))] if v > 0]
    if log:
        ax.set_yscale("log", base=10)
    ax.set_xlabel("Instances Solved", fontsize=LABEL_FS)
    ax.set_ylabel("Elapsed Time (s)", fontsize=LABEL_FS)
    ax.set_title(FAMILY[fam][1], fontsize=TITLE_FS)
    ax.grid(True, which="both", alpha=0.4)
    crowded = len(series) > 3  # five legend entries: smaller legend, smaller and lower inset
    ax.legend(fontsize=LEGEND_FS * (0.72 if crowded else 1), loc="upper left")
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.set_xlim(-5, 505)
    ax.margins(x=0)
    ax.tick_params(axis="x", labelrotation=10)
    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment("right")
    ax.set_ylim(min(all_pos) * 0.9, max(all_pos) * (1.2 if log else 1.05))
    if log:
        tick_setup(ax, mpl, True, 8)

    anchor = (0.067, 0.11, 0.9, 0.9) if log else (0.33, 0.08, 0.9, 0.9)
    size = "40%" if log else "45%"
    if crowded:
        anchor = (0.067, -0.03, 0.9, 0.9) if log else (0.33, -0.02, 0.9, 0.9)
        size = "34%"
    axins = inset_axes(ax, width=size, height=size, loc="center left", bbox_to_anchor=anchor,
                       bbox_transform=ax.transAxes, borderpad=0.3)
    for label, fixed, colour, best, tag in series:
        axins.plot(range(1, len(best) + 1), best, marker="o" if fixed else "x", linestyle="-", color=colour,
                   markersize=3, linewidth=1)
    if log:
        axins.set_yscale("log", base=10)
    axins.set_xlim((x_min - 5) if log else (x_min - 1), x_max + 1)
    axins.margins(x=0)
    axins.set_ylim(min(win_pos) * 0.9, max(win_pos) * (1.1 if log else 1.05))
    axins.grid(True, which="both", alpha=0.4)
    if log:
        tick_setup(axins, mpl, True, 7)
    pp, p1, p2 = mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.5", lw=0.8)
    pp.set_alpha(0.95)
    pp.set_linewidth(1.6)
    p1.set_alpha(0.4 if log else 0.7)
    p2.set_alpha(0.4 if log else 0.7)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{fam}_bench_rerun5_{suffix}.{ext}", dpi=300, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401  (mpl.ticker)

    out = Path(args.out or args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for fam in ("card", "ple"):
        series = load(args.dir, fam)
        figure(fam, series, out, "all", plt, mpl)
        figure(fam, [s for s in series if s[1]], out, "fixed", plt, mpl)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
