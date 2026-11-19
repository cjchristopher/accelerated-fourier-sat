#!/usr/bin/env python3
"""Harvest experiment-manager runs into one summary file per experiment, pairing stdout with stderr.

    python3 harvest_runs.py --group aaai_rerun6 --out ~/rerun6_harvest ~/gdata/experiment_results [...]

Finds every run directory (one holding stdout/ and stderr/) under the given roots whose path contains the group
name. Each array subjob writes one stdout file (INPUT_FILE=, REP=, REP_WALL=, REP_TIMEOUT=, REP_EXIT_CODE=, the PBS
usage block) and one stderr file with the same name up to the extension. A solver's X- lines go to stdout when it
prints them (FastFourierSAT) or runs with --stdout_log, and to stderr otherwise (AFSAT's logger).

Pairing stderr with runs: every AFSAT run that reaches the end logs X-CLAUSES exactly once, with X-TTFS (solved
runs only) before it and X-PPGPUBATCH / X-BATCHES after it; a run solved during warm-up logs W-TTFS instead and
stops (kept as a W-TTFS line: its time includes compilation). A run killed by the time limit logs neither. So the
k-th X-CLAUSES block in a stderr file belongs to the k-th run in the matching stdout file that exited normally
(exit code 0). A file whose block count differs from its count of such runs is reported and left unpaired.

Writes <out>/<experiment>.txt in the earlier harvest format (one INPUT_FILE= per file, then per run: REP=, the X-
lines, REP_WALL=, REP_TIMEOUT=, REP_EXIT_CODE=) and <out>/<experiment>.pbs.txt with the Service Units and
Walltime Used lines. Plain Python 3.6+, no third-party packages.
"""
import argparse
import os
import sys

KEEP = ("X-TTFS", "X-BATCHES", "X-PPGPUBATCH", "X-PPBATCH", "X-LOOP", "X-SEED")
RUN_LINES = ("REP_WALL=", "REP_TIMEOUT=", "REP_EXIT_CODE=")
# Also kept from stdout, renamed to X- lines: AFSAT's final "o <cost>" line (the fewest unsatisfied clauses found, for
# runs that end unsolved) as X-BEST, and its logged "seed=<seed>, rand_seed=..." as X-SEED (FastFourierSAT prints
# X-SEED itself when started with FFSAT_SEED).


def stem(name):
    return name.rsplit(".", 1)[0] if "." in name else name


def x_key(line):
    for key in KEEP:
        if line.startswith(key + " "):
            return key
    return None


def x_message(line):
    """The X-/W-TTFS message in a line, or None. FastFourierSAT prints them bare; AFSAT's logger prefixes them
    ("c __main__ - INFO - X-TTFS 0.3"), on stderr by default or on stdout with --stdout_log."""
    if line.startswith(("X-", "W-TTFS ")):
        return line
    starts = [i for i in (line.find(" X-"), line.find(" W-TTFS ")) if i >= 0]
    return line[min(starts) + 1:] if starts else None


def read_stdout(path):
    """Files and runs in order: list of (input_file, [run]) with run = {'rep', 'x', 'tail', 'exit'}."""
    files, pbs, run = [], [], None
    with open(path, errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("INPUT_FILE="):
                files.append((line, []))
            elif line.startswith("REP=") and files:
                run = {"rep": line, "x": [], "tail": [], "exit": None}
                files[-1][1].append(run)
            elif run is not None and x_message(line) and (x_key(x_message(line)) or x_message(line).startswith("W-")):
                run["x"].append(x_message(line))
            elif run is not None and line.startswith("o ") and line[2:].strip().isdigit():
                run["x"].append("X-BEST " + line[2:].strip())
            elif run is not None and " - seed=" in line:
                run["x"].append("X-SEED " + line.split(" - seed=", 1)[1].split(",", 1)[0])
            elif run is not None and line.startswith(RUN_LINES):
                run["tail"].append(line)
                if line.startswith("REP_EXIT_CODE="):
                    run["exit"] = line.split("=", 1)[1]
                    run = None
            elif "Service Units:" in line or "Walltime Used:" in line:
                pbs.append(line)
    return files, pbs


def read_stderr_blocks(path):
    """One list of kept X- lines per X-CLAUSES block, in order."""
    blocks, pending = [], []
    with open(path, errors="replace") as fh:
        for raw in fh:
            msg = x_message(raw.strip())
            if msg is None:
                continue
            if msg.startswith("X-CLAUSES "):
                blocks.append(pending)
                pending = []
            elif msg.startswith("W-TTFS "):
                # Solved during warm-up: AFSAT logs W-TTFS and exits without an X-CLAUSES block.
                blocks.append([msg])
                pending = []
            elif x_key(msg) == "X-TTFS":
                pending.append(msg)
            elif x_key(msg) and blocks:
                blocks[-1].append(msg)  # logged after X-CLAUSES: belongs to the run that just ended
    return blocks


def harvest(run_dir, out_dir):
    name = os.path.basename(run_dir.rstrip("/"))
    out_dir_stdout, out_dir_stderr = os.path.join(run_dir, "stdout"), os.path.join(run_dir, "stderr")
    errs = {stem(n): os.path.join(out_dir_stderr, n) for n in os.listdir(out_dir_stderr)}
    lines, pbs_lines = [], []
    n_runs = n_paired = 0
    problems = []
    for fname in sorted(os.listdir(out_dir_stdout)):
        files, pbs = read_stdout(os.path.join(out_dir_stdout, fname))
        pbs_lines += pbs
        runs = [r for _, rs in files for r in rs]
        n_runs += len(runs)
        normal = [r for r in runs if r["exit"] == "0"]
        err_path = errs.get(stem(fname))
        blocks = read_stderr_blocks(err_path) if err_path else []
        if blocks and len(blocks) == len(normal):
            for r, block in zip(normal, blocks):
                r["x"] += block
            n_paired += len(normal)
        elif blocks or (normal and not any(r["x"] for r in runs)):
            problems.append("%s: %d normal runs, %d stderr blocks%s" % (
                fname, len(normal), len(blocks), "" if err_path else " (no stderr file)"))
        for input_line, rs in files:
            lines.append(input_line)
            for r in rs:
                lines.append(r["rep"])
                lines += r["x"]
                lines += r["tail"]
    with open(os.path.join(out_dir, name + ".txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, name + ".pbs.txt"), "w") as fh:
        fh.write("\n".join(pbs_lines) + "\n")
    n_ttfs = sum(1 for ln in lines if ln.startswith("X-TTFS "))
    n_killed = sum(1 for ln in lines if ln.startswith("REP_TIMEOUT="))
    exits = {}
    for ln in lines:
        if ln.startswith("REP_EXIT_CODE="):
            code = ln.split("=", 1)[1]
            exits[code] = exits.get(code, 0) + 1
    n_files = len(set(ln for ln in lines if ln.startswith("INPUT_FILE=")))
    n_warm = sum(1 for ln in lines if ln.startswith("W-TTFS "))
    print("%-58s runs=%5d files=%4d ttfs=%5d warm=%3d killed=%3d paired=%5d exits=%s" % (
        name, n_runs, n_files, n_ttfs, n_warm, n_killed, n_paired,
        ",".join("%s:%d" % kv for kv in sorted(exits.items()))))
    for p in problems:
        print("    UNPAIRED " + p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--group", required=True, help="only run directories whose path contains this")
    ap.add_argument("--out", required=True)
    ap.add_argument("roots", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    found = []
    for root in a.roots:
        for d, subdirs, _ in os.walk(os.path.expanduser(root)):
            if "stdout" in subdirs and "stderr" in subdirs and a.group in d:
                found.append(d)
                subdirs[:] = []
    if not found:
        sys.exit("no run directories under %s matching %r" % (a.roots, a.group))
    for d in sorted(found, key=os.path.basename):
        harvest(d, a.out)


if __name__ == "__main__":
    main()
