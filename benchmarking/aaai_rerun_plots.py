"""Cactus plots of the 5-repetition benchmark rerun: current AFSAT, preprint AFSAT and FastFourierSAT.

Reads the harvested summaries (one .txt per experiment directory, see aaai_rerun_report.py) and draws, for each family
(cardinality, PLE), two figures: every series, and only the fixed batch sizes the preprint used (64 / 4096). Per
instance, "best" is the minimum time to first solution over the repetitions (as in the preprint) and "mean" the mean
with an unsolved repetition counted at 2 x timeout; best is solid, mean dashed, same colour. Legends give PAR-2.

    python benchmarking/aaai_rerun_plots.py gadi_res/rerun5 --out gadi_res/rerun5/plots
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aaai_rerun_report import par2, per_instance, read_summary  # noqa: E402

TOTAL, TIMEOUT = 500, 180.0
FAMILIES = {"card": ("Cardinality", "Cardinality constraints", "64"), "ple": ("Parity", "Parity learning with error", "4096")}


def series_label(stem):
    """(label, fixed batch?, colour key) from a harvested file name such as afsat_card_r5_batch64_<timestamp>."""
    name = stem.rsplit("_", 2)[0]  # drop the date and time stamp
    if name.startswith("ogsat"):
        return "FastFourierSAT", True, "ffsat"
    version = "AFSAT (preprint)" if "preprint" in name else "AFSAT (current)"
    batch = name.rsplit("_batch", 1)[-1]
    fixed = batch != "-1"
    return f"{version}, {'batch ' + batch if fixed else 'automatic batch'}", fixed, f"{version}{fixed}"


COLOURS = {"ffsat": "tab:grey", "AFSAT (preprint)True": "tab:blue", "AFSAT (preprint)False": "tab:cyan",
           "AFSAT (current)True": "tab:red", "AFSAT (current)False": "tab:orange"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out or args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for fam, (path_key, title, fixed_batch) in FAMILIES.items():
        rows = []
        for f in sorted(Path(args.dir).glob(f"*{fam}*.txt")):
            (stem, (reps, n_rep)), = read_summary(str(f), path_key).items()
            label, fixed, ckey = series_label(stem)
            best, mean = per_instance(reps, n_rep, TIMEOUT)
            rows.append((label, fixed, ckey, best, mean, len(reps), n_rep))
            # A run still in progress is scored over the instances it has finished, not penalised for the rest.
            pb, tb = par2(len(reps), best, TIMEOUT)
            pm, tm = par2(len(reps), mean, TIMEOUT)
            print(f"{title:28s} {label:36s} instances {len(reps):3d}/{TOTAL} reps {n_rep}  "
                  f"PAR-2 best {pb:7.3f} ({tb} unsolved)  mean {pm:7.3f} ({tm} unsolved)")
        for which in ("all", "fixed"):
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            for label, fixed, ckey, best, mean, n_inst, n_rep in rows:
                if which == "fixed" and not fixed:
                    continue
                partial = f", partial: {n_inst}/{TOTAL} instances" if n_inst < TOTAL else ""
                for times, style, kind in ((best, "-", f"best of {n_rep}"), (mean, "--", f"mean of {n_rep}")):
                    t = np.sort([x for x in times if x < TIMEOUT])
                    p, to = par2(n_inst, list(times), TIMEOUT)
                    ax.plot(np.arange(1, len(t) + 1), t, style, color=COLOURS[ckey], lw=1.4,
                            label=f"{label}, {kind} ({p:.2f}{f'; {to} unsolved' if to else ''}{partial})")
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlim(0, TOTAL + 5)
            ax.set_xlabel("instances solved")
            ax.set_ylabel("time to first solution (s)")
            sub = "all runs" if which == "all" else f"batch {fixed_batch} (as in the preprint)"
            ax.set_title(f"{title}: {sub}", fontsize=10)
            ax.legend(fontsize=6.5, loc="upper left")
            ax.grid(alpha=0.3, which="both", lw=0.4)
            fig.tight_layout()
            path = out / f"{fam}_{which}.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
