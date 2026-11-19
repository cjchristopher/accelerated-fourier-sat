#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Cost model for PGD's line-search loop strategy (solvers/loop_control.py), measured per instance and batch size.

Usage (repository root):
    python benchmarking/loop_cost_probe.py <instance> [--batches 16 64 256 1024 4096] [-u THRESH] [--tol T]
                                      [--repeats R] [--hlo-dir DIR]

Per FISTA iteration, a rolled line search runs K trips, K being the deepest search in the batch at that
iteration (points whose own search finished, or whose descent has converged, still take part); an unrolled one
always runs L = maxls steps. With c_RR the cost of one rolled trip and c_RU the cost of one unrolled step, both
measured in place, the line-search time is sum_t K_t * c_RR rolled and n_iter * L * c_RU unrolled; the rest of
the kernel is common to both. So unrolling wins when mean(K) / L > c_RU / c_RR.

For each batch size this measures:
  T_RR, T_RU     the production kernel's time per batch, line search rolled and unrolled (median of R)
  c_RR, c_RU     time per trip / per step of the line search alone, on the batch's real objective, with every
                 trial rejected (so exactly maxls trips), from the difference between maxls = 15 and maxls = 5
  f              time of one objective evaluation over the batch inside a program (slope of an unrolled chain)
  K_t            the batch's deepest search at each iteration, from an instrumented replica of the kernel's
                 iterations (stepped from the host with the batched loop's per-point freezing)
and prints the predicted T_RR from T_RU (T_RU - n_iter * L * c_RU + sum_t K_t * c_RR) next to the measured one.
--hlo-dir writes the optimised HLO of both kernels.
"""
# ruff: disable[E402]
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from functools import partial

sys.path.insert(0, os.getcwd())
import afsat  # noqa: F401  (repo XLA flags and JAX config)
import jax
import jax.numpy as jnp
import numpy as np
from jaxopt._src import base, loop, prox
from jaxopt._src.proximal_gradient import ProxGradState
from jaxopt._src.tree_util import tree_add_scalar_mul, tree_l2_norm, tree_single_dtype, tree_sub, tree_vdot
from jaxopt.projection import projection_box as box

from afsat import build_solver, get_mesh, make_batch_programs, prepare_problem, shard_tree
from solvers.loop_control import _LoopAwareProximalGradient
from utils import AFSATConfig

ap = argparse.ArgumentParser()
ap.add_argument("instance")
ap.add_argument("--batches", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
ap.add_argument("-u", type=float, default=0.0)
ap.add_argument("--tol", type=float, default=1e-3)
ap.add_argument("--maxiter", type=int, default=100)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--hlo-dir", default="")
args = ap.parse_args()


def line_search(fun, prox_grad, jit, unroll, maxls, x, x_fun_val, x_fun_grad, stepsize, decrease_factor,
                hyperparams_prox, fargs, fkwargs, force_reject=False):
    """loop_control.carried_fista_line_search, also returning its number of trips (rejected trials). With
    force_reject every trial is rejected, so the loop runs exactly maxls trips."""
    eps = jnp.finfo(x_fun_val.dtype).eps

    def insufficient(next_x, step):
        diff_x = tree_sub(next_x, x)
        fun_decrease = step * (fun(next_x, *fargs, **fkwargs) - x_fun_val)
        condition = step * tree_vdot(diff_x, x_fun_grad) + 0.5 * tree_l2_norm(diff_x, squared=True)
        bad = fun_decrease > condition + eps
        # Rejecting every trial must still depend on f, or XLA folds the test and drops the evaluation.
        return (bad | (fun_decrease <= condition + eps)) if force_reject else bad

    def body(state):
        next_step = state[1] * decrease_factor
        next_x = prox_grad(x, x_fun_grad, next_step, hyperparams_prox)
        return next_x, next_step, insufficient(next_x, next_step), state[3] + 1

    init_x = prox_grad(x, x_fun_grad, stepsize, hyperparams_prox)
    init = (init_x, stepsize, insufficient(init_x, stepsize), jnp.asarray(0))
    next_x, used, _, trips = loop.while_loop(cond_fun=lambda s: s[2], body_fun=body, init_val=init,
                                             maxiter=maxls, unroll=unroll, jit=jit)
    return next_x, used, trips


@dataclass(eq=False)
class CountingPG(_LoopAwareProximalGradient):
    """The production PGD iteration (gradient-mapping stop, carried line search), with the line search's trip
    count returned in the state's `aux` field."""

    def __post_init__(self):
        super().__post_init__()
        fun_with_aux, _, _ = base._make_funs_with_aux(fun=self.fun, value_and_grad=self.value_and_grad,
                                                      has_aux=self.has_aux)
        self._fun_plain = lambda *a, **kw: fun_with_aux(*a, **kw)[0]
        self._counting_ls = partial(line_search, self._fun_plain, self._prox_grad, self.jit, False)

    def _update_accel(self, x, state, hyperparams_prox, fargs, fkwargs):  # loop_control's, plus the count
        dtype = tree_single_dtype(x)
        y, t, stepsize = state.velocity, state.t, state.stepsize
        (y_fun_val, _), y_fun_grad = self._value_and_grad_with_aux(y, *fargs, **fkwargs)
        next_x, used, trips = self._counting_ls(self.maxls, y, y_fun_val, y_fun_grad, stepsize, self.decrease_factor,
                                                hyperparams_prox, fargs, fkwargs)
        next_stepsize = jnp.where(used <= 1e-6, 1.0, used / self.decrease_factor)
        next_t = 0.5 * (1 + jnp.sqrt(1 + 4 * t**2))
        next_y = tree_add_scalar_mul(next_x, (t - 1) / next_t, tree_sub(next_x, x))
        exhausted = used < stepsize * self.decrease_factor ** (self.maxls - 0.5)
        error = jnp.where(exhausted, jnp.inf, tree_l2_norm(tree_sub(next_x, y)) / used)
        return base.OptStep(params=next_x, state=ProxGradState(
            iter_num=state.iter_num + 1, velocity=next_y, t=next_t, stepsize=jnp.asarray(next_stepsize, dtype=dtype),
            error=jnp.asarray(error, dtype=dtype), aux=trips))


def timed(fn, *a, fresh=False, repeats=args.repeats):
    ts, out = [], None
    for _ in range(repeats + 1):
        b = [jnp.copy(v) for v in a] if fresh else a
        jax.block_until_ready(b)
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn(*b))
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts[1:]))


cfg = AFSATConfig()
cfg.runtime_common.n_devices = 1
cfg.runtime_common.unsat_thresh = args.u
cfg.optimiser.tolerance = args.tol
cfg.optimiser.max_iters = args.maxiter
prepared, prefixes, _, _ = prepare_problem(args.instance, cfg, prefix_file="")
mesh, osh, bsh = get_mesh(jax.devices()[:1])
jax.sharding.set_mesh(mesh)
objs = shard_tree(prepared.objectives, osh)
w = shard_tree(tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs), osh)
solver, _ = build_solver(cfg, prepared.objectives, objs, prepared.n_var, prepared.xor_rref_meta, prefixes)
evaluator, custom = solver._evaluator, solver._projection
L = 15  # jaxopt ProximalGradient's default maxls, as used by the production kernel
name = os.path.basename(args.instance)
print(f"# {name}: n_var {prepared.n_var}, tol {args.tol}, -u {args.u}, jax {jax.__version__}, "
      f"{jax.devices()[0].device_kind}", flush=True)

for B in args.batches:
    draw, _, _ = make_batch_programs(B, prepared.n_var, "trunc", True, False, 0.9, w, bsh)
    _, x0, fixed, _ = draw(jnp.asarray(0, dtype=jnp.int64), prefixes)
    hyper_of = (lambda fv: (-1.0, 1.0)) if custom is None else (lambda fv: fv)

    # Production kernels, line search rolled and unrolled.
    kernels = {k: solver._kernel((False, k == "RU")) for k in ("RR", "RU")}
    T, iters = {}, {}
    for k, kern in kernels.items():
        out, T[k] = timed(lambda x, fv: kern(x, fv, w), x0, fixed, fresh=True)
        iters[k] = np.asarray(out[2]).ravel()
        if args.hlo_dir:
            os.makedirs(args.hlo_dir, exist_ok=True)
            text = kern.lower(jnp.copy(x0), fixed, w).compile().as_text() or ""
            with open(os.path.join(args.hlo_dir, f"{name}.B{B}.{k}.txt"), "w") as fh:
                fh.write(text)

    # Instrumented iterations: the batch's deepest search per iteration (all points take part, as in the kernel).
    pg = CountingPG(fun=evaluator, prox=prox.make_prox_from_projection(box if custom is None else custom),
                    has_aux=True, maxiter=args.maxiter, tol=args.tol, acceleration=True, jit=True)
    init = jax.jit(jax.vmap(lambda x, fv: pg.init_state(x, hyper_of(fv), fixed_vars=fv, weights=w)))
    step = jax.jit(jax.vmap(lambda x, s, fv: pg.update(x, s, hyper_of(fv), fixed_vars=fv, weights=w)))
    x, state = x0, init(x0, fixed)
    state = state._replace(aux=jnp.zeros((B,), dtype=jnp.asarray(0).dtype))
    K = []
    for _ in range(args.maxiter):
        active = (np.asarray(state.error) > args.tol) & (np.asarray(state.iter_num) < args.maxiter)
        if not active.any():
            break
        x_new, s_new = step(x, state, fixed)
        K.append(int(np.asarray(s_new.aux).max()))
        m = jnp.asarray(active)
        keep = lambda new, old: jnp.where(m.reshape(m.shape + (1,) * (new.ndim - 1)), new, old)
        x, state = keep(x_new, x), jax.tree_util.tree_map(keep, s_new, state)
    K = np.asarray(K)

    # In-place costs: the line search alone with every trial rejected, maxls 15 and 5; and one evaluation.
    fplain = pg._fun_plain
    vg = jax.jit(jax.vmap(lambda x, fv: jax.value_and_grad(lambda z: fplain(z, fixed_vars=fv, weights=w))(x)))
    fval, grad = vg(x0, fixed)

    def ls_time(unroll, maxls):
        run = jax.jit(jax.vmap(lambda x, f, g, fv: line_search(
            fplain, pg._prox_grad, True, unroll, maxls, x, f, g, 1.0, 0.5, hyper_of(fv), (),
            {"fixed_vars": fv, "weights": w}, force_reject=True)[0]))
        return timed(run, x0, fval, grad, fixed)[1]

    c = {k: (ls_time(k == "RU", 15) - ls_time(k == "RU", 5)) / 10 for k in ("RR", "RU")}

    def chain(n):
        def f_chain(x, fv):
            acc = jnp.zeros(())
            for _ in range(n):  # each evaluation depends on the last, so none is hoisted or merged
                acc = acc + fplain(x + 1e-30 * acc, fixed_vars=fv, weights=w)
            return acc
        return jax.jit(jax.vmap(f_chain))

    t_f = (timed(chain(12), x0, fixed)[1] - timed(chain(4), x0, fixed)[1]) / 8

    n_iter = len(K)
    pred_RR = T["RU"] - n_iter * L * c["RU"] + K.sum() * c["RR"]
    print(f"B={B}: T_RR {1e3 * T['RR']:.1f} ms (pred {1e3 * pred_RR:.1f}), T_RU {1e3 * T['RU']:.1f} ms, "
          f"RU/RR speed {T['RR'] / T['RU']:.2f}; iterations {n_iter} (mean per point {iters['RR'].mean():.1f}); "
          f"K mean {K.mean():.2f} (K=0 {np.mean(K == 0):.2f}, K>=L-1 {np.mean(K >= L - 1):.2f}); "
          f"c_RR {1e6 * c['RR']:.1f} us, c_RU {1e6 * c['RU']:.1f} us, f {1e6 * t_f:.1f} us "
          f"(per point {1e9 * t_f / B:.1f} ns); unroll if mean K/L {K.mean() / L:.2f} > c_RU/c_RR "
          f"{c['RU'] / c['RR']:.2f}", flush=True)
