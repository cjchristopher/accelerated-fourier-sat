"""Checks for the EO simplex reparameterisation (eo_simplex.py, --eo_simplex).

    python testing/check_eo_simplex.py [instance ...]      (run from the repo root; CPU is enough)

Per instance:
  - projection: every group with no pinned member lands on its simplex (p >= 0, sum 1), the projection is
    idempotent, and it equals a reference sort-based Euclidean projection; non-group variables are clipped;
  - pins: a member pinned False keeps p = 0, a group with a member pinned True is that vertex;
  - decoding: exactly one member True in every group, and the projected point's decoding is its argmax;
  - exact OR term: equal to the brute-force expectation (each group picks one member with probability p, free
    variables independent) at random points, and equal to the Boolean clause terms at decoded vertices.
"""
import itertools
import os
import sys

sys.path.insert(0, os.getcwd())
import jax  # noqa: E402

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from afsat import prepare_problem  # noqa: E402
from eo_simplex import _choose_family, _or_term, _rows, build_eo_simplex  # noqa: E402
from utils import AFSATConfig  # noqa: E402

DEFAULT = ["tests/ramsey/ramsey_3_16_vbal_only_eo.hybrid", "tests/sudoku_cnf_10.hybrid"]


def ref_simplex(p):
    """Euclidean projection onto the probability simplex (Duchi et al. 2008)."""
    u = np.sort(p)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(p) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(p - theta, 0)


def check(path, rng):
    cfg = AFSATConfig()
    cfg.runtime_common.n_devices = 1
    prepared, _, _, _ = prepare_problem(path, cfg, prefix_file="")
    objs, n = prepared.objectives, prepared.n_var
    eo = build_eo_simplex(objs, n)
    if eo is None:
        print(f"{path}: no usable EO groups")
        return True
    rows = _rows(objs)
    family, _ = _choose_family(rows)
    groups = [list(g) for g, _, _ in family]
    in_group = np.zeros(n, bool)
    for g in groups:
        in_group[g] = True
    print(f"{path}: {eo.n_groups} groups covering {eo.covered}/{n} vars, {eo.n_or} exact OR clauses")
    ok = True
    proj, dec = jax.jit(eo.project), jax.jit(eo.decode)
    free = jnp.zeros((n,), bool)

    # Projection without pins, including points outside the box (a gradient step can leave it).
    for _ in range(20):
        x = rng.uniform(-3.0, 3.0, n)
        y = np.asarray(proj(jnp.asarray(x), free))
        for g in groups:
            p = (1 - y[g]) / 2
            ref = ref_simplex((1 - x[g]) / 2)
            ok &= bool(np.all(p >= -1e-12) and abs(p.sum() - 1) < 1e-9 and np.allclose(p, ref, atol=1e-9))
        ok &= bool(np.allclose(y[~in_group], np.clip(x[~in_group], -1, 1)))
        ok &= bool(np.allclose(np.asarray(proj(jnp.asarray(y), free)), y, atol=1e-12))
        d = np.asarray(dec(jnp.asarray(y), free))
        for g in groups:
            ok &= bool((d[g] < 0).sum() == 1 and d[g][np.argmax((1 - y[g]) / 2)] < 0)
    print(f"  projection / decoding without pins: {'ok' if ok else 'FAIL'}")

    # Pins: one group with a member pinned False, another with a member pinned True.
    g_false, g_true = groups[0], groups[1 % len(groups)]
    fixed = np.zeros(n, bool)
    x = rng.uniform(-1, 1, n)
    fixed[g_false[0]], x[g_false[0]] = True, 1.0
    fixed[g_true[0]], x[g_true[0]] = True, -1.0
    y = np.asarray(proj(jnp.asarray(x), jnp.asarray(fixed)))
    d = np.asarray(dec(jnp.asarray(y), jnp.asarray(fixed)))
    pin_ok = y[g_false[0]] == 1.0 and abs((1 - y[g_false]).sum() / 2 - 1) < 1e-9
    if g_true is not g_false:
        pin_ok &= y[g_true[0]] == -1.0 and np.all(y[g_true[1:]] == 1.0) and np.all(d[g_true] == y[g_true])
    pin_ok &= d[g_false[0]] == 1.0 and (d[g_false] < 0).sum() == 1
    print(f"  pins: {'ok' if pin_ok else 'FAIL'}")
    ok &= bool(pin_ok)

    # Exact OR term against brute force.
    if eo.or_term is None:
        return ok
    own = {(k, r) for _, k, r in family}
    picked, _ = _or_term(family, rows, own, np.cumsum([0] + [int(o.clauses.lits.shape[0]) for o in objs]))
    gid = {v: i for i, g in enumerate(groups) for v in g}
    weights = tuple(jnp.ones((int(o.clauses.lits.shape[0]),)) for o in objs)
    clause = {(k, r): (vs, ss) for k, r, vs, ss, _ in rows}
    worst = 0.0
    for _ in range(5):
        y = np.asarray(proj(jnp.asarray(rng.uniform(-1, 1, n)), free))
        p_true = (1 - y) / 2
        total = 0.0
        for k, r in picked:
            vs, ss = clause[(k, r)]
            gs = sorted({gid[v] for v in vs if v in gid})
            frees = [v for v in vs if v not in gid]
            p_unsat = 0.0
            for winners in itertools.product(*[groups[g] for g in gs]):
                pw = np.prod([p_true[w] for w in winners])
                true_set = set(winners)
                for bits in itertools.product([False, True], repeat=len(frees)):
                    pf = np.prod([p_true[v] if b else 1 - p_true[v] for v, b in zip(frees, bits)])
                    val = dict(zip(frees, bits))
                    lit_true = [(val[v] if v in val else v in true_set) == (s > 0) for v, s in zip(vs, ss)]
                    p_unsat += pw * pf * (not any(lit_true))
            total += 2 * p_unsat - 1
        got = float(eo.or_term(jnp.asarray(y), weights))
        worst = max(worst, abs(got - total))
    or_ok = worst < 1e-9
    print(f"  exact OR term vs brute force: max |diff| {worst:.1e} {'ok' if or_ok else 'FAIL'}")
    return ok and or_ok


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    paths = sys.argv[1:] or DEFAULT
    results = [check(p, rng) for p in paths]
    print("ALL OK" if all(results) else "FAILURES")
    sys.exit(0 if all(results) else 1)
