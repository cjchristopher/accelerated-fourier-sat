#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Cross-check the two spectral projected gradient implementations: AFSAT's JAXopt-based rule (AFSAT_PGD=spg,
_LoopAwareSPG in loop_control_all_rules.py, in place as solvers/loop_control.py) and the Optimistix-style solver
(solvers/optx_ext, ProjectedGradient with step_size="spectral"; not yet in the repository). They share no code, so
agreeing iterates are evidence that both implement SPG2.

Usage (repository root; runs on the CPU, where both are deterministic):
    python benchmarking/pgd_rules/check_spg.py <instance> [--batch 8] [--iters 1 3 10 30]

For each iteration count N, both run exactly N iterations (tolerance 0) from the same starting points; the check
passes when the iterates agree to 1e-9 in every coordinate. Exit status is non-zero on failure.
"""
# ruff: disable[E402]
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.getcwd())
import afsat  # noqa: F401
import jax

jax.config.update("jax_platform_name", os.environ["JAX_PLATFORMS"].split(",")[0])  # afsat selects the GPU
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from jaxopt.projection import projection_box as box

from afsat import build_solver, get_mesh, make_batch_programs, prepare_problem, shard_tree
from solvers.loop_control import LoopAwareProjectedGradient
from solvers.optx_ext import ProjectedGradient
from utils import AFSATConfig

ap = argparse.ArgumentParser()
ap.add_argument("instance")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--iters", type=int, nargs="+", default=[1, 3, 10, 30])
args = ap.parse_args()

cfg = AFSATConfig()
cfg.runtime_common.n_devices = 1
prepared, prefixes, _, _ = prepare_problem(args.instance, cfg, prefix_file="")
mesh, osh, bsh = get_mesh(jax.devices()[:1])
jax.sharding.set_mesh(mesh)
objs = shard_tree(prepared.objectives, osh)
w = shard_tree(tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs), osh)
solver, _ = build_solver(cfg, prepared.objectives, objs, prepared.n_var, prepared.xor_rref_meta, prefixes)
evaluator = solver._evaluator
if solver._projection is not None:
    sys.exit("check_spg.py covers box-constrained instances only (this one has a custom projection)")
draw, _, _ = make_batch_programs(args.batch, prepared.n_var, "uniform", True, False, 0.9, w, bsh)
_, x0, fixed, _ = draw(jnp.asarray(0, dtype=jnp.int64), prefixes)
n = prepared.n_var
ok = True
for iters in args.iters:
    jx = LoopAwareProjectedGradient(fun=evaluator, projection=box, maxiter=iters, has_aux=True, tol=0.0,
                                    method="spg")
    x_j = jax.jit(jax.vmap(lambda x, fv: jx.run(x, (-1.0, 1.0), fixed_vars=fv, weights=w)[0]))(x0, fixed)
    pg = ProjectedGradient(rtol=0.0, atol=0.0, step_size="spectral", acceleration=False, max_accepted=iters)

    def optx_one(x, fv):
        sol = optx.minimise(lambda y, a: evaluator(y, a, w), pg, x, fv, has_aux=True, throw=False,
                            options={"bounds": (-jnp.ones(n), jnp.ones(n))}, max_steps=iters * 20)
        return sol.value, sol.stats["num_accepted"]

    x_o, acc = jax.jit(jax.vmap(optx_one))(x0, fixed)
    dx = float(np.abs(np.asarray(x_j) - np.asarray(x_o)).max())
    moved = float(np.abs(np.asarray(x_j) - np.asarray(x0)).max())  # zero would make the comparison vacuous
    passed = dx <= 1e-9 and moved > 0 and bool(np.all(np.asarray(acc) == iters))
    ok &= passed
    print(f"{os.path.basename(args.instance)} N={iters}: moved up to {moved:.3f}, max |x_jaxopt - x_optx| {dx:.2e}, "
          f"optx accepted {np.asarray(acc).min()}-{np.asarray(acc).max()}  {'PASS' if passed else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
