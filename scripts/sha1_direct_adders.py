"""Rewrite the Tseitin adders of a sha1-sat XOR-form instance into a direct encoding without auxiliary variables.

    python scripts/sha1_direct_adders.py IN_xor.cnf OUT.cnf

sha1-sat's add2 (with Tseitin adders and `--xor`) encodes bit i >= 1 of r = a + b through three auxiliaries:
    t0 = a XOR b,  t1 = a AND b,  t2 = t0 AND c_in,  c_out = t1 OR t2,  r = t0 XOR c_in.
The direct encoding of the same bit is
    r XOR a XOR b XOR c_in = 0   (one XOR line)  and  c_out = MAJ(a, b, c_in)   (six ternary clauses),
which is equivalent once t0, t1 and t2 are eliminated. The rewrite is applied per bit wherever both of the bit's
XOR lines are present, so it also works on a relaxation (whose high bits are already dropped). The auxiliaries are
left in the file but unconstrained; `aux_values` recomputes them from a model, for checking against the original.

Adder internals are found from the `c var` symbol table: each add2 declares four consecutive 31-bit blocks carry,
t0, t1, t2 (the add5 word temporaries, also labelled t0..t2, are 32 bits wide and are not touched).
"""
import re
import sys


def read(path):
    lines, blocks = [], []
    for raw in open(path):
        s = raw.strip()
        if not s:
            continue
        m = re.match(r"c var (\d+)/(\d+) (.*)", s)
        if m:
            blocks.append((int(m.group(1)), int(m.group(2)), m.group(3).strip()))
        lines.append(s)
    return lines, blocks


def adders(blocks):
    """(carry, t0, t1, t2) start variables of every add2's 31-bit internal blocks."""
    out = []
    for i in range(len(blocks) - 3):
        quad = blocks[i:i + 4]
        if [b[2] for b in quad] == ["carry", "t0", "t1", "t2"] and all(b[1] == 31 for b in quad):
            out.append(tuple(b[0] for b in quad))
    return out


def rewrite(lines, blocks):
    """The rewritten line list, and the per-bit definitions (t0, t1, t2, a, b, c_in) for recomputing the auxiliaries."""
    cons = [(i, s) for i, s in enumerate(lines) if s[0] not in "cp"]
    lits = {i: [int(t) for t in (s[1:] if s[0] == "x" else s).split()[:-1]] for i, s in cons}
    is_x = {i: s[0] == "x" for i, s in cons}
    by_var = {}
    for i, ls in lits.items():
        for l in ls:
            by_var.setdefault(abs(l), []).append(i)

    drop, add, defs = set(), [], []
    for c0, t00, t10, t20 in adders(blocks):
        for j in range(31):  # bit i = j + 1
            t0, t1, t2, c_in = t00 + j, t10 + j, t20 + j, c0 + j
            c_out = c0 + j + 1 if j + 1 < 31 else None
            xs = [i for i in by_var.get(t0, []) if is_x[i]]
            def_x = [i for i in xs if -t0 in lits[i]]          # x -t0 a b      : t0 = a XOR b
            sum_x = [i for i in xs if t0 in lits[i]]            # x -r t0 c_in   : r = t0 XOR c_in
            if len(def_x) != 1 or len(sum_x) != 1:
                continue                                         # this bit is not in the file (relaxation)
            ab = [l for l in lits[def_x[0]] if abs(l) != t0]
            rest = [l for l in lits[sum_x[0]] if abs(l) != t0]   # -r and c_in
            if len(ab) != 2 or len(rest) != 2 or c_in not in rest:
                raise ValueError("unexpected adder shape at t0=%d" % t0)
            a, b = ab
            gates = [i for v in (t1, t2) for i in by_var.get(v, []) if not is_x[i]]
            if c_out is not None:
                out_or = [i for i in by_var.get(c_out, []) if not is_x[i] and
                          any(abs(l) in (t1, t2) for l in lits[i])]
                gates += out_or
            drop.update([def_x[0], sum_x[0], *gates])
            new = ["x " + " ".join(map(str, rest + [a, b])) + " 0"]   # (-r) ^ c_in ^ a ^ b = 1
            if c_out is not None and out_or:
                for x, y in ((a, b), (a, c_in), (b, c_in)):
                    new += ["%d %d %d 0" % (c_out, -x, -y), "%d %d %d 0" % (-c_out, x, y)]
            add.append((sum_x[0], new))
            defs.append((t0, t1, t2, a, b, c_in))
    first_new = dict(add)
    out = []
    for i, s in enumerate(lines):
        if i in first_new:
            out.extend(first_new[i])          # the new constraints take the place of the old sum line
        elif i not in drop:
            out.append(s)
    return out, defs


def aux_values(model, defs):
    """Extend a model of the rewritten instance (dict var -> bool) with the eliminated auxiliaries."""
    val = lambda l: model[abs(l)] == (l > 0)  # noqa: E731
    for t0, t1, t2, a, b, c_in in defs:
        model[t0] = val(a) != val(b)
        model[t1] = val(a) and val(b)
        model[t2] = model[t0] and model[abs(c_in)] == (c_in > 0)
    return model


def main():
    src, dst = sys.argv[1], sys.argv[2]
    lines, blocks = read(src)
    out, defs = rewrite(lines, blocks)
    n_cnf = sum(1 for s in out if s[0] not in "cpx")
    n_x = sum(1 for s in out if s[0] == "x")
    with open(dst, "w") as g:
        for s in out:
            if s[0] == "p":
                parts = s.split()
                s = "p cnf %s %d" % (parts[2], n_cnf)   # header counts CNF lines, as the generator does
            g.write(s + "\n")
    before = sum(1 for s in lines if s[0] not in "cp")
    print("%s: %d bits rewritten; constraints %d -> %d (%d XOR, %d clauses)"
          % (dst, len(defs), before, n_cnf + n_x, n_x, n_cnf))


if __name__ == "__main__":
    main()
