#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Verification harness for the Walsh-Fourier evaluation modes in fe_spectrum.py (AFSAT_FE_EVAL).

Usage:
    python testing/check_fe_spectrum.py [problem_file ...]

Every mode is checked against an oracle that shares no code with fe_spectrum.py: the clause's
multilinear extension computed as E[f(b)] under independent rounding (FourierSAT Thm 6), with
the distribution of the number of true literals built by the plain sequential recurrence, and
each clause type's meaning written out here.

Checks:
    values      every mode (folded and "_full") on homogeneous and mixed objectives built by AFSAT's
                own ClauseProcessor (OR, CARD, AMO, EO, NAE, EK; lengths 3-120), at interior points,
                0.99 x vertices and vertices, with the OR/NAE closed forms switched off so the
                transform itself is checked. Spectrum-based modes must match at every length; the
                original "esp" kernel is only required to below 20 literals (its known ceiling is
                ~50) and its error at longer lengths is reported.
    closed      the OR/NAE closed forms (lengths 2-200, and an OR objective of mixed lengths, so
                padded), values and vertex gradients; and that other types are left to the transform.
    gradients   autodiff gradient against the exact multilinear derivative
                dFE/da_i = (FE|a_i=1 - FE|a_i=-1) / 2 at vertices.
    default     AFSAT_FE_EVAL unset selects folded nodes, and an objective longer than the node
                form's range falls back to the spectrum form and stays exact.
    instances   (optional) for each problem file, the full objective and gradient of the default
                mode against the original kernel (esp_full), which agree on short-clause instances.

Exit status is non-zero if a required check fails.
"""
# ruff: disable[E402]
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
os.environ.pop("AFSAT_FE_EVAL", None)

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from boolean_whf import ClauseProcessor, ClauseSignature
from fe_spectrum import closed_form_eval, fe_eval_mode, make_clause_eval, node_max_len

MODES = [("esp", False), ("esp", True), ("spec", False), ("spec", True), ("nodes", False), ("nodes", True)]
TOL = 1e-11  # absolute, on values in [-1, 1]
ESP_TRUSTED_LEN = 20


def mode_name(base: str, half: bool) -> str:
    return base if half else f"{base}_full"


def satisfied(sig: ClauseSignature, c: int) -> bool:
    """Oracle semantics: is a clause of this signature satisfied with c of its literals true?"""
    n, k = sig.len, sig.card
    return {
        "cnf": c >= 1, "card": c >= k, "ek": c == k, "eo": c == 1, "amo": c <= 1, "nae": 0 < c < n,
    }[sig.type]


def oracle(sig: ClauseSignature, a: np.ndarray) -> float:
    """E[f(b)] with literal i true (b_i = -1) independently with probability (1 - a_i) / 2."""
    dist = np.array([1.0])
    for p in (1.0 - a) / 2.0:
        dist = np.concatenate([dist * (1.0 - p), [0.0]]) + np.concatenate([[0.0], dist * p])
    return float(sum(d * (-1.0 if satisfied(sig, c) else 1.0) for c, d in enumerate(dist)))


def build(sigs: list[ClauseSignature], rng, n_var: int = 400):
    """A homogeneous (one signature) or mixed objective from AFSAT's ClauseProcessor, with random signed literals."""
    clauses = [(rng.choice(n_var, s.len, replace=False) + 1) * rng.choice([-1, 1], s.len) for s in sigs]
    if len(sigs) == 1:
        return ClauseProcessor().process(sigs, np.stack(clauses)), sigs * 1, n_var
    return ClauseProcessor().process(sigs, clauses), sigs, n_var


def literal_values(obj, x: np.ndarray, n_clauses: int) -> np.ndarray:
    """sign * x[lits], as the evaluator forms it (padded positions are masked by the evaluator)."""
    lits, sign = np.asarray(obj.clauses.lits), np.asarray(obj.clauses.sign)
    return (np.broadcast_to(sign, lits.shape) * x[lits])[:n_clauses]


def points(n_var: int, rng) -> dict[str, list[np.ndarray]]:
    return {
        "interior": [rng.uniform(-1, 1, n_var) for _ in range(3)],
        "0.99 vertex": [0.99 * rng.choice([-1.0, 1.0], n_var) for _ in range(3)],
        "vertex": [rng.choice([-1.0, 1.0], n_var) for _ in range(3)] + [-np.ones(n_var), np.ones(n_var)],
    }


def check_objective(label: str, obj, sigs: list[ClauseSignature], n_var: int, rng) -> int:
    failures = 0
    per_row = len(sigs) > 1 or obj.clauses.lits.shape[0] == len(sigs)
    n_rows = obj.clauses.lits.shape[0]
    row_sig = sigs if per_row else sigs * n_rows
    lens = [s.len for s in row_sig]
    pts = points(n_var, rng)
    refs = {cls: [np.array([oracle(s, a[r, : s.len]) for r, s in enumerate(row_sig)])
                  for a in (literal_values(obj, x, n_rows) for x in xs)] for cls, xs in pts.items()}
    for base, half in MODES:
        mode = mode_name(base, half)
        ev = jax.jit(make_clause_eval(obj, base, half))
        worst = 0.0
        for cls, xs in pts.items():
            for x, ref in zip(xs, refs[cls]):
                got = np.asarray(ev(jnp.asarray(literal_values(obj, x, n_rows))))
                worst = max(worst, float(np.max(np.abs(got - ref))))
        required = base != "esp" or max(lens) < ESP_TRUSTED_LEN
        ok = worst <= TOL or not required
        failures += not ok
        tag = "PASS" if worst <= TOL else ("FAIL" if required else "known (esp ceiling)")
        print(f"  {label:34} {mode:10} max |error| {worst:8.1e}  {tag}")
    return failures


def check_closed_forms(rng) -> int:
    """OR/NAE closed forms against the oracle (values and vertex gradients); other types get no closed form."""
    failures = 0
    cases = [[ClauseSignature("cnf", n, 0)] * 8 for n in (2, 3, 10, 200)]
    cases += [[ClauseSignature("nae", n, 0)] * 8 for n in (3, 7, 200)]
    cases += [[ClauseSignature("cnf", n, 0) for n in (2, 3, 5, 9, 3, 2)]]  # one OR objective, padded rows
    for sigs in cases:
        n_var = 2 * max(s.len for s in sigs) + 50
        obj, sigs, n_var = build(sigs, rng, n_var=n_var)
        ev = closed_form_eval(obj)
        if ev is None:
            failures += 1
            print(f"  {str(sigs[0]):34} no closed form built  FAIL")
            continue
        ev = jax.jit(ev)
        n_rows = obj.clauses.lits.shape[0]
        row_sig = sigs if len(sigs) == n_rows else sigs * n_rows
        worst = 0.0
        for xs in points(n_var, rng).values():
            for x in xs:
                a = literal_values(obj, x, n_rows)
                ref = np.array([oracle(s, a[r, : s.len]) for r, s in enumerate(row_sig)])
                worst = max(worst, float(np.max(np.abs(np.asarray(ev(jnp.asarray(a))) - ref))))
        # Vertex gradient of the first row, against the exact multilinear derivative.
        sig = row_sig[0]
        a = literal_values(obj, rng.choice([-1.0, 1.0], n_var), n_rows)
        g = np.asarray(jax.grad(lambda z: ev(z)[0])(jnp.asarray(a)))[0, : sig.len]
        exact = np.array([(oracle(sig, np.r_[a[0, :i], 1.0, a[0, i + 1 : sig.len]])
                           - oracle(sig, np.r_[a[0, :i], -1.0, a[0, i + 1 : sig.len]])) / 2 for i in range(sig.len)])
        gerr = float(np.max(np.abs(g - exact)))
        ok = worst <= TOL and gerr <= TOL
        failures += not ok
        label = f"{sig.type} n={sig.len}" if len({s.len for s in row_sig}) == 1 else "cnf mixed lengths (padded)"
        print(f"  {label:34} max |error| {worst:8.1e}, max |grad error| {gerr:8.1e}  {'PASS' if ok else 'FAIL'}")
    for sig in [ClauseSignature("card", 9, 3), ClauseSignature("eo", 5, 0), ClauseSignature("xor", 3, 0)]:
        obj, _, _ = build([sig] * 4, rng)
        ok = closed_form_eval(obj) is None
        failures += not ok
        print(f"  {str(sig):34} left to the transform  {'PASS' if ok else 'FAIL'}")
    return failures


def check_gradients(rng) -> int:
    failures = 0
    for sig in [ClauseSignature("card", 11, 4), ClauseSignature("eo", 50, 0), ClauseSignature("amo", 120, 0)]:
        obj = ClauseProcessor().process([sig], np.arange(1, sig.len + 1)[None, :])  # identity literals
        for base, half in MODES[2:]:
            ev = make_clause_eval(obj, base, half)
            f = lambda a: jnp.sum(ev(a[None, :]))
            a = jnp.asarray(rng.choice([-1.0, 1.0], sig.len))
            g = np.asarray(jax.grad(f)(a))
            exact = np.array([(oracle(sig, np.asarray(a.at[i].set(1.0))) - oracle(sig, np.asarray(a.at[i].set(-1.0)))) / 2
                              for i in range(sig.len)])
            err = float(np.max(np.abs(g - exact)))
            ok = err <= TOL
            failures += not ok
            print(f"  {str(sig):50} {mode_name(base, half):10} max |grad error| {err:8.1e}  {'PASS' if ok else 'FAIL'}")
    return failures


def check_default(rng) -> int:
    failures = 0
    mode = fe_eval_mode()
    ok = mode == ("nodes", True)
    failures += not ok
    print(f"  AFSAT_FE_EVAL unset -> {mode}  {'PASS' if ok else 'FAIL'}")
    long_len = node_max_len() + 24
    sig = ClauseSignature("card", long_len, long_len // 3)
    obj, sigs, n_var = build([sig], rng, n_var=2 * long_len)
    failures += check_objective(f"fallback, CARD n={long_len}", obj, sigs, n_var, rng)
    ev = jax.jit(make_clause_eval(obj, "nodes", True))
    x = rng.choice([-1.0, 1.0], n_var)
    got = float(np.asarray(ev(jnp.asarray(literal_values(obj, x, 1))))[0])
    ref = oracle(sig, literal_values(obj, x, 1)[0])
    ok = np.isfinite(got) and abs(got - ref) <= TOL
    failures += not ok
    print(f"  nodes requested at n={long_len} > {node_max_len()}: |error| {abs(got - ref):.1e}  {'PASS' if ok else 'FAIL'}")
    return failures


def check_instance(path: str) -> int:
    import logging

    logging.basicConfig(level=logging.ERROR)
    import afsat  # noqa: F401  (repo JAX config)
    import solvers.optimisers as O
    from afsat import prepare_problem
    from utils import AFSATConfig

    cfg = AFSATConfig()
    cfg.runtime_common.n_devices = 1
    prepared, _, _, _ = prepare_problem(path, cfg, prefix_file="")
    objs = prepared.objectives
    kmax = max(o.clauses.lits.shape[1] for o in objs)
    weights = tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs)
    fixed = jnp.zeros((prepared.n_var,), bool)
    rng = np.random.default_rng(0)
    xs = jnp.asarray(np.concatenate([rng.uniform(-1, 1, (4, prepared.n_var)),
                                     0.99 * rng.choice([-1.0, 1.0], (4, prepared.n_var))]))
    out = {}
    for mode in ["esp_full", None]:
        if mode is None:
            os.environ.pop("AFSAT_FE_EVAL", None)
        else:
            os.environ["AFSAT_FE_EVAL"] = mode
        ev, vf = O.build_eval_verify(objs, False)
        if prepared.xor_rref_meta is not None:  # as afsat.py: only the projector may own the XOR clauses
            ev, _ = O.drop_projected_xor_evaluators(objs, ev)
        se, _ = O.seq_eval_verify(ev, vf, xor_rref_meta=prepared.xor_rref_meta)
        out[mode] = jax.jit(jax.vmap(jax.value_and_grad(lambda z: se(z, fixed, weights)[0])))(xs)
    os.environ.pop("AFSAT_FE_EVAL", None)
    (f0, g0), (f1, g1) = out["esp_full"], out[None]
    df = float(jnp.max(jnp.abs(f1 - f0) / jnp.maximum(1.0, jnp.abs(f0))))
    dg = float(jnp.max(jnp.abs(g1 - g0)))
    required = kmax < ESP_TRUSTED_LEN
    ok = (df <= 1e-12 and dg <= 1e-9) or not required
    tag = "PASS" if df <= 1e-12 and dg <= 1e-9 else ("FAIL" if required else "differs (longest clause beyond esp ceiling)")
    print(f"  {path}: longest clause {kmax}; default vs esp_full: rel |df| {df:.1e}, |dg| {dg:.1e}  {tag}")
    return int(not ok)


def main() -> int:
    rng = np.random.default_rng(0)
    failures = 0
    os.environ["AFSAT_FE_CLOSED"] = "0"  # check the transform itself on OR/NAE too
    print("values (homogeneous objectives):")
    for sig in [ClauseSignature("cnf", 3, 0), ClauseSignature("cnf", 10, 0), ClauseSignature("card", 16, 5),
                ClauseSignature("amo", 10, 0), ClauseSignature("eo", 3, 0), ClauseSignature("nae", 7, 0),
                ClauseSignature("ek", 12, 4), ClauseSignature("card", 50, 17), ClauseSignature("eo", 120, 0),
                ClauseSignature("card", 120, 39)]:
        n_var = 400
        obj = ClauseProcessor().process([sig], np.stack([(rng.choice(n_var, sig.len, replace=False) + 1)
                                                          * rng.choice([-1, 1], sig.len) for _ in range(8)]))
        failures += check_objective(str(sig), obj, [sig] * 8, n_var, rng)
    print("values (mixed objective: types and lengths padded together):")
    mixed = [ClauseSignature("cnf", 3, 0), ClauseSignature("card", 9, 3), ClauseSignature("eo", 5, 0),
             ClauseSignature("amo", 7, 0), ClauseSignature("nae", 4, 0), ClauseSignature("cnf", 2, 0)]
    obj, sigs, n_var = build(mixed, rng)
    failures += check_objective("mixed OR/CARD/EO/AMO/NAE", obj, sigs, n_var, rng)
    print("gradients at vertices:")
    failures += check_gradients(rng)
    print("default mode and long-clause fallback:")
    failures += check_default(rng)
    os.environ.pop("AFSAT_FE_CLOSED", None)
    print("OR/NAE closed forms:")
    failures += check_closed_forms(rng)
    if len(sys.argv) > 1:
        print("instances (default mode vs original kernel):")
        for path in sys.argv[1:]:
            failures += check_instance(path)
    print(f"\n{'FAILED: ' + str(failures) + ' check(s)' if failures else 'all required checks passed'}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
