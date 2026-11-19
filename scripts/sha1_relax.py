"""Low-k carry-aligned relaxation of a sha1-sat preimage instance, for plain CNF and native-XOR (`x` line) files.

    python scripts/sha1_relax.py INSTANCE.cnf --bits K [--out-cnf R.cnf] [--out-dag R.dag] [--out-meta R.json]
    python scripts/sha1_relax.py INSTANCE.cnf --bits K --compare-dag OTHER.dag

The relaxation keeps every constraint of the message expansion, the constants and the fixed hash bits, plus those
round and feed-forward adder constraints whose bit position is below K. Carries only move upwards, so the kept low
slice of each adder is exact for its low K output bits and needs nothing from the dropped high bits. The relaxation
is a subset of the instance's constraints, so every preimage satisfies it. Its models, projected onto the low K bits
of each free state word a[5..r-1] (the trace), are the candidates a later exact check extends or refutes.

A constraint's bit position is the highest bit offset among its variables that belong to the adder being encoded:
the carry and t0..t2 temporaries and the round's outputs f[i] and a[i+5] (round i), or the carry and t temporaries
and the h_out words (feed-forward). Input words are excluded, because rotations move their high bits to low positions.

Constraints are numbered in file order with `x` lines included, which is how Dagster numbers them, so a DAG written
here is valid for the instance file as given. `--compare-dag` checks the kept set against node 0 of another DAG
over the same file (for example one built by a CNF-only tool on the plain CNF twin).

Needs the generator's comment lines (the `c var` symbol table and its stage markers); a comment-stripped file fails.
"""
import argparse
import hashlib
import json
import re
import sys


def load(path):
    """Constraints in file order as (is_xor, lits), the variable labels, the stage markers and the header."""
    cons, blocks, events, n_var = [], [], [], None
    for line in open(path):
        s = line.strip()
        if not s:
            continue
        if s[0] == "p":
            n_var = int(s.split()[2])
        elif s[0] == "c":
            body = s[1:].strip()
            m = re.match(r"var (\d+)/(\d+) (.*)", body)
            if m:
                blocks.append((int(m.group(1)), int(m.group(2)), m.group(3).strip()))
                events.append((len(cons), "var", m.group(3).strip()))
            else:
                events.append((len(cons), "marker", body))
        else:
            is_xor = s[0] == "x"
            lits = [int(t) for t in (s[1:] if is_xor else s).split()]
            if lits[-1] != 0:
                raise ValueError("constraint not terminated by 0: %s" % s[:60])
            cons.append((is_xor, lits[:-1]))
    if not blocks:
        raise ValueError("%s has no `c var` symbol table (comment-stripped?)" % path)
    if sum(1 for _, kind, body in events if kind == "marker" and body == "sha1") > 1:
        raise ValueError("more than one SHA-1 encoding (collision instance); only preimages are supported")
    return cons, blocks, events, n_var


def relaxation(cons, blocks, events, bits):
    """Indices of the kept constraints, the trace variables, the number of rounds and the label table."""
    stages, rounds, labels = attribute(cons, blocks, events)
    keep = [idx for idx, (_, _, pos) in enumerate(stages) if pos < bits]
    trace = [labels["a[%d]" % i] + b for i in range(5, rounds) for b in range(bits)]
    return keep, trace, rounds, labels


def attribute(cons, blocks, events):
    """Per constraint (stage, round, bit position); stage is ROUND, FINAL or OTHER (expansion, constants, fixed
    bits), round is -1 outside ROUND, and OTHER has position -1 so every relaxation keeps it."""
    info = {}
    for start, count, label in blocks:
        for off in range(count):
            info[start + off] = (label, off)
    labels = {label: start for start, _, label in blocks}

    rounds = next(int(m.group(1)) for _, kind, body in events
                  if kind == "marker" and (m := re.match(r"parameter nr_rounds = (\d+)", body)))
    f_start = {}
    for idx, kind, body in events:
        m = re.match(r"f\[(\d+)\]$", body) if kind == "var" else None
        if m:
            f_start.setdefault(int(m.group(1)), idx)
    if sorted(f_start) != list(range(rounds)):
        raise ValueError("expected f[0..%d] declarations, found %s" % (rounds - 1, sorted(f_start)))

    # Feed-forward: from the add2 marker opening the adder that first touches h_out, up to the fixed-bit units.
    h_out = {v for start, count, label in blocks if label.startswith("h_out") for v in range(start, start + count)}
    first_h = next(i for i in range(f_start[0], len(cons)) if any(abs(l) in h_out for l in cons[i][1]))
    final_start = max(idx for idx, kind, body in events if kind == "marker" and body == "add2" and idx <= first_h)
    fix_start = next((idx for idx, kind, body in events
                      if kind == "marker" and idx >= final_start and body.startswith(("Fix", "eq"))), len(cons))
    round_bounds = [f_start[i] for i in range(rounds)] + [final_start]

    def position(lits, names, prefix=None):
        offs = [info[abs(l)][1] for l in lits if abs(l) in info and
                (info[abs(l)][0] in names or (prefix and info[abs(l)][0].startswith(prefix)))]
        return max(offs) if offs else 0

    stages, rnd = [], 0
    adder = {"carry", "t0", "t1", "t2"}
    for idx, (_, lits) in enumerate(cons):
        if f_start[0] <= idx < final_start:
            while idx >= round_bounds[rnd + 1]:
                rnd += 1
            stages.append(("ROUND", rnd, position(lits, adder | {"f[%d]" % rnd, "a[%d]" % (rnd + 5)})))
        elif final_start <= idx < fix_start:
            stages.append(("FINAL", -1, position(lits, adder, prefix="h_out")))
        else:
            stages.append(("OTHER", -1, -1))
    return stages, rounds, labels


def ranges(idx):
    """Compress sorted integers into Dagster's a-b,c range syntax."""
    out, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(str(idx[i]) if i == j else "%d-%d" % (idx[i], idx[j]))
        i = j + 1
    return ",".join(out)


def parse_ranges(text):
    out = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instance")
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--out-cnf", help="relaxation as a standalone instance (x lines kept)")
    ap.add_argument("--out-dag", help="two-node Dagster DAG over INSTANCE: relaxation -> exact formula")
    ap.add_argument("--out-meta", help="JSON: kept indices, trace variables, provenance")
    ap.add_argument("--compare-dag", help="compare the kept set with node 0 of this DAG")
    a = ap.parse_args()

    cons, blocks, events, n_var = load(a.instance)
    keep, trace, rounds, labels = relaxation(cons, blocks, events, a.bits)
    n_xor = sum(1 for x, _ in cons if x)
    k_xor = sum(1 for i in keep if cons[i][0])
    print("r=%d, %d-bit relaxation: %d of %d constraints (%d of %d XOR); trace %d bits over a[5..%d]"
          % (rounds, a.bits, len(keep), len(cons), k_xor, n_xor, len(trace), rounds - 1))

    if a.compare_dag:
        lines = open(a.compare_dag).read().split("\n")
        node0 = parse_ranges(lines[lines.index("CLAUSES:") + 1].split(":", 1)[1])
        ours = set(keep)
        print("compare with node 0 of %s: %s (ours only %d, theirs only %d)"
              % (a.compare_dag, "IDENTICAL" if ours == node0 else "DIFFERENT", len(ours - node0), len(node0 - ours)))

    if a.out_cnf:
        with open(a.out_cnf, "w") as g:
            g.write("c %d-bit carry-aligned relaxation of %s\n" % (a.bits, a.instance))
            for start, count, label in blocks:
                g.write("c var %d/%d %s\n" % (start, count, label))
            g.write("c parameter nr_rounds = %d\n" % rounds)
            g.write("p cnf %d %d\n" % (n_var, len(keep) - k_xor))  # header counts CNF lines, as the generator does
            for i in keep:
                is_xor, lits = cons[i]
                g.write(("x " if is_xor else "") + " ".join(map(str, lits)) + " 0\n")
    if a.out_dag:
        message = [labels["w[%d]" % i] + b for i in range(16) for b in range(32)]
        with open(a.out_dag, "w", newline="\n") as g:  # Dagster rejects trailing blank lines
            g.write("DAG-FILE\nNODES:2\nGRAPH:\n0->1:%s\nCLAUSES:\n0:%s\n1:0-%d\nREPORTING:\n%s\n"
                    % (ranges(trace), ranges(keep), len(cons) - 1, ranges(message)))
    if a.out_meta:
        digest = hashlib.sha256(open(a.instance, "rb").read()).hexdigest()
        json.dump({"instance": a.instance, "instance_sha256": digest, "bits": a.bits, "rounds": rounds,
                   "n_var": n_var, "n_constraints": len(cons), "kept": keep, "trace": trace},
                  open(a.out_meta, "w"))


if __name__ == "__main__":
    sys.exit(main())
