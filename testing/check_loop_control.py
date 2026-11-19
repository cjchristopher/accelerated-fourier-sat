#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Verification harness for the loop strategies (solvers/loop_control.py, Optimiser.run).

Usage:
    python testing/check_loop_control.py <problem_file> [...]

On one batch of 16 starting points per instance:

    steps       (required) the loop-aware solvers take the same steps as stock jaxopt, which shares no code
                with them: LoopAwareProjectedGradient (FISTA rule, as stock) with its line search rolled and unrolled, and
                LoopAwareLBFGSB, each stepped with `update` for the first 5 iterations from the same points.
                Iterates must agree to 1e-10 and step sizes up to round-off, unless stock jaxopt against
                itself in another program already diverges further (L-BFGS-B's active-set choice can flip on
                1 ulp); then within 10x of that control.
    runs        (report) per-point final results of every Optimiser kernel against stock jaxopt run to
                completion, next to a control: stock jaxopt against itself compiled inside another program.
                PGD descents amplify round-off chaotically (a 1-ulp difference flips a line-search decision
                within ~20 steps), so whole runs can legitimately differ; the kernels should differ no more
                than the control does.
    rule        (required) the strategy Optimiser.run picks by batch size: everything rolled, except PGD's
                line search unrolled from PGD_LS_UNROLL_MIN_BATCH points per device.

Exit status is non-zero if a required check fails.
"""
# ruff: disable[E402]
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.ERROR)

import afsat  # noqa: F401  (repo JAX config: x64)
import jax
import jax.numpy as jnp
import numpy as np
from jaxopt import LBFGSB, ProjectedGradient
from jaxopt.projection import projection_box as box

import solvers.optimisers as O
from afsat import prepare_problem
from samplers import sample_assignments
from solvers.loop_control import PGD_LS_UNROLL_MIN_BATCH, LoopAwareLBFGSB, LoopAwareProjectedGradient
from utils import AFSATConfig

STEPS = 5
TOL_X = 1e-10


def step_trace(solver, algo, x0, fixed, weights, steps=STEPS, extra_output=False):
    """Iterates and step sizes for the first `steps` updates, vmapped over the batch. `extra_output` compiles the
    same computation inside a slightly different program (an unused extra output), as a round-off control."""
    if algo == "pgd":
        kw = lambda fv: dict(fixed_vars=fv, weights=weights, hyperparams_proj=(-1, 1))
        init = lambda x, fv: solver.init_state(x, **kw(fv))
        upd = lambda x, st, fv: solver.update(x, st, **kw(fv))
    else:
        bounds = lambda x: (-jnp.ones_like(x), jnp.ones_like(x))
        init = lambda x, fv: solver.init_state(x, bounds(x), fixed_vars=fv, weights=weights)
        upd = lambda x, st, fv: solver.update(x, st, bounds(x), fixed_vars=fv, weights=weights)

    def run(x, fv):
        def body(c, _):
            x, st = c
            x, st = upd(x, st, fv)
            return (x, st), ((x, st.stepsize, jnp.sum(x)) if extra_output else (x, st.stepsize))

        _, hist = jax.lax.scan(body, (x, init(x, fv)), None, length=steps)
        return hist[:2]

    xs, ss = jax.jit(jax.vmap(run))(x0, fixed)
    return np.asarray(xs), np.asarray(ss)


def full_run(se, sv, algo, x0, fixed, weights, extra_output=False):
    """Stock jaxopt (everything rolled) run to completion: per-point (iterations, unsatisfied clauses)."""
    if algo == "pgd":
        solver = ProjectedGradient(fun=se, projection=box, maxiter=100, has_aux=True, tol=1e-3, unroll=False)
        solve = lambda x, fv: solver.run(x, fixed_vars=fv, weights=weights, hyperparams_proj=(-1, 1))
    else:
        solver = LBFGSB(fun=se, maxiter=100, has_aux=True, tol=1e-3, unroll=False)
        solve = lambda x, fv: solver.run(init_params=x, fixed_vars=fv, weights=weights,
                                         bounds=(-jnp.ones_like(x), jnp.ones_like(x)))

    def one(x, fv):
        x_opt, state = solve(x, fv)
        out = (state.iter_num, jnp.sum(sv(se(x_opt, fv, weights)[1][0])))
        return out + (jnp.sum(x_opt),) if extra_output else out

    res = jax.jit(jax.vmap(one))(x0, fixed)
    return np.asarray(res[0]), np.asarray(res[1])


def check_instance(path: str) -> int:
    cfg = AFSATConfig()
    cfg.runtime_common.n_devices = 1
    prepared, prefixes, _, _ = prepare_problem(path, cfg, prefix_file="")
    objs = prepared.objectives
    weights = tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs)
    ev, vf = O.build_eval_verify(objs, False)
    if prepared.xor_rref_meta is not None:  # as afsat.py: only the projector may own the XOR clauses
        ev, _ = O.drop_projected_xor_evaluators(objs, ev)
    se, sv = O.seq_eval_verify(ev, vf, xor_rref_meta=prepared.xor_rref_meta)
    x0, fixed = sample_assignments(jax.random.PRNGKey(7), 16, prepared.n_var, "bias",
                                   None if prefixes is None else jnp.asarray(prefixes))
    print(f"=== {path}")
    failures = 0

    # Stock jaxopt's ProjectedGradient is FISTA, so the step comparison uses the FISTA rule (the default is spg).
    variants = {
        "pgd": [("line search rolled", LoopAwareProjectedGradient(fun=se, projection=box, maxiter=100, has_aux=True,
                                                                  tol=1e-3, unroll=False, ls_unroll=False,
                                                                  method="fista")),
                ("line search unrolled", LoopAwareProjectedGradient(fun=se, projection=box, maxiter=100, has_aux=True,
                                                                    tol=1e-3, unroll=False, ls_unroll=True,
                                                                    method="fista"))],
        "lbfgsb": [("line search rolled", LoopAwareLBFGSB(fun=se, maxiter=100, has_aux=True, tol=1e-3, unroll=False))],
    }
    stock = {"pgd": ProjectedGradient(fun=se, projection=box, maxiter=100, has_aux=True, tol=1e-3, unroll=False),
             "lbfgsb": LBFGSB(fun=se, maxiter=100, has_aux=True, tol=1e-3, unroll=False)}
    for algo in ["pgd", "lbfgsb"]:
        ref_x, ref_s = step_trace(stock[algo], algo, x0, fixed, weights)
        ctl_x, _ = step_trace(stock[algo], algo, x0, fixed, weights, extra_output=True)
        control = float(np.max(np.abs(ctl_x - ref_x)))
        # L-BFGS-B's Cauchy point sorts breakpoints and picks an active set, so a 1-ulp difference can flip a bound
        # within a few steps. Stock against itself in another program measures how far that alone goes.
        tol = max(TOL_X, 10 * control)
        for label, solver in variants[algo]:
            xs, ss = step_trace(solver, algo, x0, fixed, weights)
            dx = float(np.max(np.abs(xs - ref_x)))
            ds = float(np.max(np.abs(ss - ref_s) / np.maximum(np.abs(ref_s), 1e-300)))
            ok = dx <= tol and (ds <= 1e-12 or control > TOL_X)
            failures += not ok
            print(f"  {algo:6} steps 1-{STEPS}, {label:20}: max |dx| {dx:.1e} (control {control:.1e}), "
                  f"max rel |d stepsize| {ds:.1e}  {'PASS' if ok else 'FAIL'}")

        ref_iters, ref_unsat = full_run(se, sv, algo, jnp.array(x0), fixed, weights)
        ctl_iters, ctl_unsat = full_run(se, sv, algo, jnp.array(x0), fixed, weights, extra_output=True)
        control = int(np.sum((ctl_iters != ref_iters) | (ctl_unsat != ref_unsat)))
        opt = O.Optimiser(se, sv, algorithm=algo, maxiter=100, tol=1e-3)
        combos = [(o, ls) for o in (False, True) for ls in ((False, True) if algo == "pgd" else (False,))]
        line = []
        for loops in combos:
            results = opt._kernel(loops)(jnp.array(x0), fixed, weights)
            iters, unsat_ct = np.asarray(results[2]).ravel(), np.asarray(results[3]).ravel()
            line.append(f"{'U' if loops[0] else 'R'}{'U' if loops[1] else 'R'} {int(np.sum((iters != ref_iters) | (unsat_ct != ref_unsat)))}")
        print(f"  {algo:6} full runs, points differing from stock (outer/line search R=rolled U=unrolled): "
              f"{', '.join(line)}; control (stock vs stock in another program): {control}")

        picks = {n: opt._loops_for(jnp.zeros((n, 1))) for n in (16, PGD_LS_UNROLL_MIN_BATCH - 1, PGD_LS_UNROLL_MIN_BATCH)}
        want = {n: (False, algo == "pgd" and n >= PGD_LS_UNROLL_MIN_BATCH) for n in picks}
        ok = picks == want
        failures += not ok
        print(f"  {algo:6} strategy by points per device: "
              + ", ".join(f"{n}: {'U' if o else 'R'}{'U' if ls else 'R'}" for n, (o, ls) in picks.items())
              + f"  {'PASS' if ok else 'FAIL'}")
    return failures


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    failures = sum(check_instance(path) for path in sys.argv[1:])
    print(f"\n{'FAILED: ' + str(failures) + ' check(s)' if failures else 'all required checks passed'}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
