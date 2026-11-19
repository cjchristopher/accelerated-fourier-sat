# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""Separate unroll flags for the jaxopt solvers AFSAT batches with vmap.

jaxopt applies one `unroll` flag to both the iteration loop and the line search nested in it. Under vmap a rolled
loop (lax.while_loop) runs until the batch's slowest point is done and pays a batch-wide condition check on every
trip; an unrolled loop (a fixed-length lax.scan) skips the checks but always runs to its limit. The subclasses
below give the line search its own flag (`ls_unroll`); their iterates are the same as stock jaxopt's
(scripts/check_loop_control.py).

The strategy is static, from V100 measurements (16-2048 points per device, SHA-1 r20-r50, random 3-SAT, sudoku,
Ramsey, cardinality; throughput relative to everything rolled):

  outer loop       always rolled. Unrolling it never paid off: PGD 0.91x (geometric mean), down to 0.37x;
                   L-BFGS-B 1.01x.
  L-BFGS-B         line search rolled: its zoom search accepts the first trial on ~99% of steps.
  PGD line search  unrolled from PGD_LS_UNROLL_MIN_BATCH points per device. A rolled search runs until the batch's
                   slowest point accepts; with ~1000+ points nearly every step has a point that needs most of the
                   trials, so the checks are pure overhead: 1.35-2.7x faster there (worst 0.96x, Ramsey). Below
                   that the early exit wins (down to 0.50x unrolled, sudoku at 256).

A per-batch adaptive switch between these kernels was tried and dropped: it averaged 1.03x and chose the wrong
kernel at large batches.

The PGD subclass also replaces jaxopt's stopping measure (AFSAT_STOP below). jaxopt's accelerated update stops on
||x_{k+1} - x_k|| / s_next, where s_next is the step for the *next* iteration: twice the step used after a
successful line search (decrease_factor 0.5), and 1.0 once the used step has fallen to 1e-6 or below. Two faults
follow. The momentum part of x_{k+1} - x_k does not vanish at a stationary point, so a descent drifting along an
exactly flat direction never stops; and a collapsed line search divides a tiny move by 1.0 and reports
convergence. The replacement is the gradient mapping at the point the step was taken from,
||x_{k+1} - y_k|| / s_used = ||y_k - P(y_k - s_used grad f(y_k))|| / s_used, which is zero exactly at stationary
points of f over the box (Beck, First-Order Methods in Optimization, SIAM 2017, ch. 10); jaxopt's non-accelerated
update and its optimality_fun already measure this quantity. A line search that used all its trials without
meeting sufficient decrease reports an infinite error, so it never counts as convergence.

The PGD subclass also replaces jaxopt's FISTA line search (carried_fista_line_search). jaxopt evaluates the
sufficient-decrease test, and with it the objective, in the loop condition. Under vmap, JAX evaluates a batched
loop predicate twice per trip: in the condition, reduced over the batch, and in the body, to select the points that
advance. XLA compiles the two copies of the objective independently, and nothing makes them round alike; on JAX
0.11 its fusion autotuner can emit one with Triton and the other natively, with different summation orders. Where
the projected step is zero, as at converged vertices, the test compares f(x) with itself against an absolute eps
of 2.2e-16, so one ulp decides it. When the condition says "continue" and the body says "done", that point never
advances and the loop never exits (PLE at tol 1e-12 hung this way; scripts/livelock/). The replacement evaluates
the test once per trial in the body and carries it, so the condition only reads a stored flag. Trial points and
accepted steps are unchanged, and a rolled search now evaluates the objective once per trial instead of twice.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jaxopt import LBFGSB, ProjectedGradient, ProximalGradient
from jaxopt._src import base, loop, prox
from jaxopt._src.linesearch_util import _setup_linesearch
from jaxopt._src.proximal_gradient import ProxGradState
from jaxopt._src.tree_util import (
    tree_add_scalar_mul, tree_l2_norm, tree_single_dtype, tree_sub, tree_vdot, tree_zeros_like,
)

PGD_LS_UNROLL_MIN_BATCH = 1024

# AFSAT_PGD selects PGD's update rule, for benchmarking alternatives (all stop on the gradient mapping):
#   "fista"       FISTA with jaxopt's backtracking (default; the iterates of every run so far)
#   "fista_proj"  the same, with the extrapolated point projected onto the feasible set before it is evaluated
#   "pg"          projected gradient without momentum, with the same backtracking
#   "spg"         spectral projected gradient (_LoopAwareSPG below)
#   "fista_bb"    safeguarded FISTA with Barzilai-Borwein initial steps, monotone (_LoopAwareFistaBB below)
#   "fista_nmbb"  the same with a non-monotone acceptance reference (eta = 0.85, as in nmAPG)
#   "fista_spg"   FISTA momentum with spectral projected gradient steps (_LoopAwareFistaSPG below)
#   "ag"          Ghadimi-Lan accelerated gradient, feasible iterates, non-convex guarantee (_LoopAwareAG below)
#   "at"          Auslender-Teboulle / Tseng accelerated gradient, feasible iterates, convex theory only
PGD_ENV = "AFSAT_PGD"
# With "fista_proj": the bound b of the box [-b, b] the extrapolated point is clipped to (default 1, the box).
EXTRAP_BOUND_ENV = "AFSAT_EXTRAP_BOUND"
PGD_METHODS = ("fista", "fista_proj", "pg", "spg", "fista_bb", "fista_nmbb", "fista_spg", "ag", "at")


def pgd_method() -> str:
    raw = os.environ.get(PGD_ENV, "fista").strip().lower()
    if raw not in PGD_METHODS:
        raise ValueError(f"{PGD_ENV}={raw!r}: expected one of {', '.join(PGD_METHODS)}")
    return raw

# AFSAT_STOP selects the PGD stopping measure: "gradmap" (default) is the gradient mapping described above,
# "legacy" is jaxopt's ||x_{k+1} - x_k|| / s_next, kept to reproduce earlier runs.
STOP_ENV = "AFSAT_STOP"


def stop_measure() -> str:
    raw = os.environ.get(STOP_ENV, "gradmap").strip().lower()
    if raw not in ("gradmap", "legacy"):
        raise ValueError(f"{STOP_ENV}={raw!r}: expected 'gradmap' or 'legacy'")
    return raw

# AFSAT_LOOPS overrides the rule for benchmarking: two letters, outer loop then line search, R = rolled and
# U = unrolled (so "UU" is jaxopt's unroll=True and "RR" its unroll=False). "auto" (default) is the rule above.
LOOPS_ENV = "AFSAT_LOOPS"


def forced_loops() -> Optional[tuple[bool, bool]]:
    raw = os.environ.get(LOOPS_ENV, "auto").strip()
    if raw.lower() == "auto":
        return None
    if len(raw) != 2 or set(raw.upper()) - {"R", "U"}:
        raise ValueError(f"{LOOPS_ENV}={raw!r}: expected 'auto' or two letters from R/U, e.g. RR, RU, UR, UU")
    return raw[0].upper() == "U", raw[1].upper() == "U"


def choose_loops(algorithm: str, points_per_device: int) -> tuple[bool, bool]:
    """(outer loop unrolled, line search unrolled) for a batch of this size."""
    forced = forced_loops()
    if forced is not None:
        return forced
    return False, algorithm == "pgd" and points_per_device >= PGD_LS_UNROLL_MIN_BATCH


def carried_fista_line_search(fun, prox_grad, jit, unroll, maxls, x, x_fun_val, x_fun_grad, stepsize,
                              decrease_factor, hyperparams_prox, args, kwargs):
    """jaxopt's fista_line_search (same signature, trial points and accepted step) with the sufficient-decrease
    test evaluated once per trial in the loop body and carried in the loop state; the loop condition only reads it
    (module docstring)."""
    eps = jnp.finfo(x_fun_val.dtype).eps

    def insufficient(next_x, step):
        diff_x = tree_sub(next_x, x)
        fun_decrease = step * (fun(next_x, *args, **kwargs) - x_fun_val)
        condition = step * tree_vdot(diff_x, x_fun_grad) + 0.5 * tree_l2_norm(diff_x, squared=True)
        return fun_decrease > condition + eps

    def body(state):
        next_step = state[1] * decrease_factor
        next_x = prox_grad(x, x_fun_grad, next_step, hyperparams_prox)
        return next_x, next_step, insufficient(next_x, next_step)

    init_x = prox_grad(x, x_fun_grad, stepsize, hyperparams_prox)
    next_x, used, _ = loop.while_loop(
        cond_fun=lambda state: state[2], body_fun=body, init_val=(init_x, stepsize, insufficient(init_x, stepsize)),
        maxiter=maxls, unroll=unroll, jit=jit,
    )
    return next_x, used


@dataclass(eq=False)
class _LoopAwareProximalGradient(ProximalGradient):
    """ProximalGradient whose FISTA line search carries its test and has its own unroll flag, and which stops on
    the gradient mapping (module docstring) unless `legacy_stop` is set."""

    ls_unroll: bool = False
    legacy_stop: bool = False
    project_extrapolation: bool = False  # "fista_proj": project FISTA's extrapolated point onto the feasible set
    # With project_extrapolation, clip the extrapolated point to [-b, b] instead (box problems only; 1.0 is the
    # feasible set itself). An experiment on how far FISTA's excursions outside the box should go.
    extrapolation_bound: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        fun_with_aux, _, _ = base._make_funs_with_aux(
            fun=self.fun, value_and_grad=self.value_and_grad, has_aux=self.has_aux
        )
        self._fun_without_aux = lambda *a, **kw: fun_with_aux(*a, **kw)[0]
        ls = partial(carried_fista_line_search, self._fun_without_aux, self._prox_grad, self.jit, self.ls_unroll)
        self._fista_line_search = jax.jit(ls, static_argnums=(0,)) if self.jit else ls

    def _update(self, x, state, hyperparams_prox, args, kwargs):
        """Projected gradient without momentum ("pg"): jaxopt's _update with the stopping measure of
        _update_accel (gradient mapping over the step used; an exhausted search never counts as convergence)."""
        line_search = not callable(self.stepsize) and self.stepsize <= 0
        if self.legacy_stop or not line_search:
            return super()._update(x, state, hyperparams_prox, args, kwargs)
        dtype = tree_single_dtype(x)
        stepsize = state.stepsize
        (x_fun_val, aux), x_fun_grad = self._value_and_grad_with_aux(x, *args, **kwargs)
        next_x, used = self._fista_line_search(
            self.maxls, x, x_fun_val, x_fun_grad, stepsize, self.decrease_factor, hyperparams_prox, args, kwargs
        )
        next_stepsize = jnp.where(used <= 1e-6, 1.0, used / self.decrease_factor)
        exhausted = used < stepsize * self.decrease_factor ** (self.maxls - 0.5)
        error = jnp.where(exhausted, jnp.inf, tree_l2_norm(tree_sub(next_x, x)) / used)
        next_state = ProxGradState(
            iter_num=state.iter_num + 1, stepsize=jnp.asarray(next_stepsize, dtype=dtype),
            error=jnp.asarray(error, dtype=dtype), aux=aux,
        )
        return base.OptStep(params=next_x, state=next_state)

    def _update_accel(self, x, state, hyperparams_prox, args, kwargs):
        line_search = not callable(self.stepsize) and self.stepsize <= 0
        if self.legacy_stop or not line_search:
            return super()._update_accel(x, state, hyperparams_prox, args, kwargs)
        # jaxopt's _update_accel and _iter, with the step policy unchanged and only the error replaced.
        dtype = tree_single_dtype(x)
        y, t, stepsize = state.velocity, state.t, state.stepsize
        (y_fun_val, aux), y_fun_grad = self._value_and_grad_with_aux(y, *args, **kwargs)
        next_x, used = self._fista_line_search(
            self.maxls, y, y_fun_val, y_fun_grad, stepsize, self.decrease_factor, hyperparams_prox, args, kwargs
        )
        next_stepsize = jnp.where(used <= 1e-6, 1.0, used / self.decrease_factor)
        next_t = 0.5 * (1 + jnp.sqrt(1 + 4 * t**2))
        next_y = tree_add_scalar_mul(next_x, (t - 1) / next_t, tree_sub(next_x, x))
        if self.project_extrapolation and self.extrapolation_bound == 1.0:
            next_y = self.prox(next_y, hyperparams_prox, 1.0)
        elif self.project_extrapolation:
            b = self.extrapolation_bound
            next_y = jax.tree_util.tree_map(lambda v: jnp.clip(v, -b, b), next_y)
        # The search shrinks the step by decrease_factor per rejected trial, so the used step is
        # stepsize * decrease_factor**k; k == maxls means the first maxls trials were rejected and the last was
        # returned unchecked. Half a factor of slack absorbs rounding for any decrease_factor.
        exhausted = used < stepsize * self.decrease_factor ** (self.maxls - 0.5)
        error = jnp.where(exhausted, jnp.inf, tree_l2_norm(tree_sub(next_x, y)) / used)
        next_state = ProxGradState(
            iter_num=state.iter_num + 1, velocity=next_y, t=next_t,
            stepsize=jnp.asarray(next_stepsize, dtype=dtype), error=jnp.asarray(error, dtype=dtype), aux=aux,
        )
        return base.OptStep(params=next_x, state=next_state)


class SPGState(NamedTuple):
    """Spectral projected gradient state; `iter_num` and `error` drive jaxopt's run loop as for ProxGradState."""
    iter_num: Any
    stepsize: Any  # the spectral step used by the last iteration
    error: Any
    aux: Any
    x_prev: Any  # the iterate and gradient the last iteration started from (for the Barzilai-Borwein step)
    g_prev: Any
    f_hist: Any  # objective at the last `memory` iterates, newest first (-inf where unfilled)


def spg_line_search(fun, jit, unroll, maxls, x, d, f_ref, slope_gd, f_tol, decrease_factor, args, kwargs):
    """Backtracking along the segment x + lam * d (lam = 1, decrease_factor, ...) until
    f(x + lam d) <= f_ref + lam * slope_gd + f_tol, with the test carried in the loop state as in
    carried_fista_line_search. Returns (lam, still_insufficient); the second is True only when all maxls
    reductions were rejected, in which case the last trial is returned unchecked."""

    def insufficient(lam):
        return fun(tree_add_scalar_mul(x, lam, d), *args, **kwargs) > f_ref + lam * slope_gd + f_tol

    def body(state):
        lam = state[0] * decrease_factor
        return lam, insufficient(lam)

    one = jnp.ones_like(f_ref)
    lam, bad = loop.while_loop(cond_fun=lambda state: state[1], body_fun=body, init_val=(one, insufficient(one)),
                               maxiter=maxls, unroll=unroll, jit=jit)
    return lam, bad


@dataclass(eq=False)
class _LoopAwareSPG(_LoopAwareProximalGradient):
    """Spectral projected gradient ("spg"), algorithm SPG2 of Birgin, Martinez and Raydan, "Nonmonotone spectral
    projected gradient methods on convex sets", SIAM J. Optim. 10 (2000).

    Each iteration takes the projected direction d = P(x - a g) - x for the Barzilai-Borwein step
    a = (s.s)/(s.y), s and y being the last change in iterate and gradient, clipped to [step_min, step_max]
    (step_max when s.y <= 0, i.e. no positive curvature along the last step; the first iteration uses
    1 / ||P(x - g) - x||_inf). It then backtracks along the segment x + lam d, which stays feasible, until the
    non-monotone Armijo test f(x + lam d) <= max(last `memory` values of f) + slope lam g.d holds. The
    objective may rise between iterations but never above the recent maximum; this converges to stationary
    points for smooth non-convex objectives on closed convex sets, which is what the boxes and the XOR projection
    give. A rounding allowance of f_tol_ulps ulp of f is added to the test (the trial's f is evaluated by a
    different kernel from the one that computed f(x)). There is no momentum, so every trial lies in the feasible
    set.

    Stopping, as for the other rules here: the gradient mapping at unit step, ||P(x - g) - x||, which is zero
    exactly at stationary points and, unlike a mapping at the spectral step, cannot be made small by a long step;
    an exhausted search reports an infinite error (the last trial, at lam = decrease_factor**maxls, is kept).
    Each iteration costs one value-and-gradient and one objective evaluation per trial, as FISTA's does.
    """

    memory: int = 10
    slope: float = 1e-4
    step_min: float = 1e-10
    step_max: float = 1e10
    f_tol_ulps: float = 8.0

    def __post_init__(self):
        super().__post_init__()
        ls = partial(spg_line_search, self._fun_without_aux, self.jit, self.ls_unroll)
        self._spg_line_search = jax.jit(ls, static_argnums=(0,)) if self.jit else ls

    def init_state(self, init_params, hyperparams_prox, *args, **kwargs) -> SPGState:
        del hyperparams_prox
        aux = self.fun(init_params, *args, **kwargs)[1] if self.has_aux else None
        dtype = tree_single_dtype(init_params)
        return SPGState(
            iter_num=jnp.asarray(0), stepsize=jnp.asarray(1.0, dtype=dtype), error=jnp.asarray(jnp.inf, dtype=dtype),
            aux=aux, x_prev=init_params, g_prev=tree_zeros_like(init_params),
            f_hist=jnp.full((self.memory,), -jnp.inf, dtype=dtype),
        )

    def update(self, params, state, hyperparams_prox, *args, **kwargs) -> base.OptStep:
        x = params
        dtype = tree_single_dtype(x)
        (fx, aux), g = self._value_and_grad_with_aux(x, *args, **kwargs)
        unit = tree_sub(self._prox_grad(x, g, 1.0, hyperparams_prox), x)  # projected gradient at unit step
        s, y = tree_sub(x, state.x_prev), tree_sub(g, state.g_prev)
        sy, ss = tree_vdot(s, y), tree_vdot(s, s)
        spectral = jnp.where(sy > 0, jnp.clip(ss / jnp.where(sy > 0, sy, 1.0), self.step_min, self.step_max),
                             self.step_max)
        unit_inf = jnp.max(jnp.abs(unit))
        first = jnp.clip(1.0 / jnp.where(unit_inf > 0, unit_inf, 1.0), self.step_min, self.step_max)
        step = jnp.where(state.iter_num == 0, first, spectral)
        d = tree_sub(self._prox_grad(x, g, step, hyperparams_prox), x)
        f_hist = jnp.roll(state.f_hist, 1).at[0].set(fx)
        f_tol = self.f_tol_ulps * jnp.finfo(dtype).eps * jnp.maximum(1.0, jnp.abs(fx))
        lam, exhausted = self._spg_line_search(
            self.maxls, x, d, jnp.max(f_hist), self.slope * tree_vdot(g, d), f_tol, self.decrease_factor, args, kwargs
        )
        next_x = tree_add_scalar_mul(x, lam, d)
        error = jnp.where(exhausted, jnp.inf, tree_l2_norm(unit))
        next_state = SPGState(
            iter_num=state.iter_num + 1, stepsize=jnp.asarray(step, dtype=dtype),
            error=jnp.asarray(error, dtype=dtype), aux=aux, x_prev=x, g_prev=g, f_hist=f_hist,
        )
        return base.OptStep(params=next_x, state=next_state)


def carried_fista_line_search_f(fun, prox_grad, jit, unroll, maxls, x, x_fun_val, x_fun_grad, stepsize,
                                decrease_factor, hyperparams_prox, args, kwargs):
    """carried_fista_line_search, also returning f at the returned point (computed by the search anyway)."""
    eps = jnp.finfo(x_fun_val.dtype).eps

    def trial(next_x, step):
        f_next = fun(next_x, *args, **kwargs)
        diff_x = tree_sub(next_x, x)
        condition = step * tree_vdot(diff_x, x_fun_grad) + 0.5 * tree_l2_norm(diff_x, squared=True)
        return step * (f_next - x_fun_val) > condition + eps, f_next

    def body(state):
        next_step = state[1] * decrease_factor
        next_x = prox_grad(x, x_fun_grad, next_step, hyperparams_prox)
        return (next_x, next_step) + trial(next_x, next_step)

    init_x = prox_grad(x, x_fun_grad, stepsize, hyperparams_prox)
    next_x, used, bad, f_next = loop.while_loop(
        cond_fun=lambda state: state[2], body_fun=body, init_val=(init_x, stepsize) + trial(init_x, stepsize),
        maxiter=maxls, unroll=unroll, jit=jit,
    )
    return next_x, used, bad, f_next


class FistaBBState(NamedTuple):
    """Safeguarded FISTA state; `iter_num` and `error` drive jaxopt's run loop as for ProxGradState."""
    iter_num: Any
    stepsize: Any  # fallback initial step for the next search (jaxopt's growth rule from the step last used)
    error: Any
    aux: Any
    velocity: Any  # the (projected) extrapolated point y the next iteration evaluates
    t: Any
    y_prev: Any  # the point and gradient the last iteration evaluated, for the Barzilai-Borwein step
    g_prev: Any
    f_x: Any  # f at the current iterate x (inf before the first)
    c: Any  # the acceptance reference: f_x when monotone, else the Zhang-Hager average of recent f_x (inf at first)
    q: Any  # the averaging weight behind c (0 before the first accepted step)


@dataclass(eq=False)
class _LoopAwareFistaBB(_LoopAwareProximalGradient):
    """Safeguarded FISTA with Barzilai-Borwein initial steps ("fista_bb").

    One iteration from the iterate x and the extrapolated point y:
      1. f and its gradient g at y. The search's first step is the Barzilai-Borwein step (s.s)/(s.r), s and r
         being the change in evaluation point and in gradient since the last iteration, capped at step_max; when
         s.r <= 0 it is jaxopt's grown step (the step last used, divided by decrease_factor).
      2. FISTA's backtracking on the quadratic upper bound from y gives a trial point z = P(y - a g).
      3. Safeguard (monotone APG: Beck and Teboulle's MFISTA with the sufficient decrease of Li and Lin, NeurIPS
         2015): z is accepted only if its search succeeded and f(z) <= f(x) - delta ||z - y||^2 (with a
         rounding allowance of f_tol_ulps ulp of f). Accepted: x <- z and FISTA's momentum, with the extrapolated
         point projected onto the feasible set. Rejected: x stays, the momentum restarts (t = 1, y = x), and the
         next iteration is a plain projected gradient step from x, which the upper-bound test makes a descent
         step. So f never increases along the iterates, and over any two iterations it falls by a sufficient
         amount or x is stationary; this is the property the convergence arguments for non-convex accelerated
         gradient rest on.
    With nonmonotone_eta = eta > 0 ("fista_nmbb") the reference in 3 is not f(x) but the average
    c_{k+1} = (eta q_k c_k + f(x_{k+1})) / q_{k+1}, q_{k+1} = eta q_k + 1 (Zhang and Hager, SIAM J. Optim. 14,
    2004), updated every iteration as in Li and Lin's non-monotone APG: f may rise above its last value, but
    stays below a weighted average of its recent values, and the same convergence arguments apply.
    Stopping: the gradient mapping ||z - y|| / a of an accepted step; a rejected step reports an infinite error.
    The cost per iteration is FISTA's: one value-and-gradient and one evaluation per trial.
    """

    delta: float = 1e-4
    step_max: float = 1e3
    f_tol_ulps: float = 8.0
    nonmonotone_eta: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        ls = partial(carried_fista_line_search_f, self._fun_without_aux, self._prox_grad, self.jit, self.ls_unroll)
        self._ls_f = jax.jit(ls, static_argnums=(0,)) if self.jit else ls

    def init_state(self, init_params, hyperparams_prox, *args, **kwargs) -> FistaBBState:
        del hyperparams_prox
        aux = self.fun(init_params, *args, **kwargs)[1] if self.has_aux else None
        dtype = tree_single_dtype(init_params)
        return FistaBBState(
            iter_num=jnp.asarray(0), stepsize=jnp.asarray(1.0, dtype=dtype), error=jnp.asarray(jnp.inf, dtype=dtype),
            aux=aux, velocity=init_params, t=jnp.asarray(1.0, dtype=dtype), y_prev=init_params,
            g_prev=tree_zeros_like(init_params), f_x=jnp.asarray(jnp.inf, dtype=dtype),
            c=jnp.asarray(jnp.inf, dtype=dtype), q=jnp.asarray(0.0, dtype=dtype),
        )

    def update(self, params, state, hyperparams_prox, *args, **kwargs) -> base.OptStep:
        x, y, t = params, state.velocity, state.t
        dtype = tree_single_dtype(x)
        (f_y, aux), g = self._value_and_grad_with_aux(y, *args, **kwargs)
        s, r = tree_sub(y, state.y_prev), tree_sub(g, state.g_prev)
        sr, ss = tree_vdot(s, r), tree_vdot(s, s)
        bb = jnp.minimum(ss / jnp.where(sr > 0, sr, 1.0), self.step_max)
        step = jnp.where(sr > 0, bb, state.stepsize)
        z, used, failed, f_z = self._ls_f(
            self.maxls, y, f_y, g, step, self.decrease_factor, hyperparams_prox, args, kwargs
        )
        f_tol = self.f_tol_ulps * jnp.finfo(dtype).eps * jnp.maximum(1.0, jnp.abs(state.c))
        accept = ~failed & (f_z <= state.c - self.delta * tree_l2_norm(tree_sub(z, y), squared=True) + f_tol)
        next_t = jnp.where(accept, 0.5 * (1 + jnp.sqrt(1 + 4 * t**2)), 1.0)
        extrapolated = self.prox(tree_add_scalar_mul(z, (t - 1) / next_t, tree_sub(z, x)), hyperparams_prox, 1.0)
        next_x = jax.tree_util.tree_map(lambda a, b: jnp.where(accept, a, b), z, x)
        next_y = jax.tree_util.tree_map(lambda a, b: jnp.where(accept, a, b), extrapolated, x)
        error = jnp.where(accept, tree_l2_norm(tree_sub(z, y)) / used, jnp.inf)
        f_next = jnp.where(accept, f_z, state.f_x)
        # Reference for the next test: f(x) when monotone (eta = 0), else the running average. Before the first
        # accepted step q = 0 and c = inf, and q * c is not formed.
        q_next = self.nonmonotone_eta * state.q + 1.0
        weighted = jnp.where(state.q > 0, self.nonmonotone_eta * state.q * state.c, 0.0)
        c_next = jnp.where(jnp.isfinite(f_next), (weighted + f_next) / q_next, jnp.inf)
        q_next = jnp.where(jnp.isfinite(f_next), q_next, 0.0)
        next_state = FistaBBState(
            iter_num=state.iter_num + 1,
            stepsize=jnp.asarray(jnp.where(used <= 1e-6, 1.0, used / self.decrease_factor), dtype=dtype),
            error=jnp.asarray(error, dtype=dtype), aux=aux, velocity=next_y, t=jnp.asarray(next_t, dtype=dtype),
            y_prev=y, g_prev=g, f_x=jnp.asarray(f_next, dtype=dtype), c=jnp.asarray(c_next, dtype=dtype),
            q=jnp.asarray(q_next, dtype=dtype),
        )
        return base.OptStep(params=next_x, state=next_state)


def spg_line_search_f(fun, jit, unroll, maxls, x, d, f_ref, slope_gd, f_tol, decrease_factor, args, kwargs):
    """spg_line_search, also returning f at the returned trial (computed by the search anyway)."""

    def trial(lam):
        f_trial = fun(tree_add_scalar_mul(x, lam, d), *args, **kwargs)
        return f_trial > f_ref + lam * slope_gd + f_tol, f_trial

    def body(state):
        lam = state[0] * decrease_factor
        return (lam,) + trial(lam)

    one = jnp.ones_like(f_ref)
    lam, bad, f_trial = loop.while_loop(cond_fun=lambda state: state[1], body_fun=body, init_val=(one,) + trial(one),
                                        maxiter=maxls, unroll=unroll, jit=jit)
    return lam, bad, f_trial


class FistaSPGState(NamedTuple):
    """FISTA-momentum spectral projected gradient state; `iter_num` and `error` drive jaxopt's run loop."""
    iter_num: Any
    stepsize: Any  # the spectral step used by the last iteration
    error: Any
    aux: Any
    velocity: Any  # the (projected) extrapolated point y the next iteration evaluates
    t: Any
    y_prev: Any  # the point and gradient the last iteration evaluated, for the Barzilai-Borwein step
    g_prev: Any
    f_hist: Any  # f at the last `memory` accepted iterates, newest first (-inf where unfilled)


@dataclass(eq=False)
class _LoopAwareFistaSPG(_LoopAwareSPG):
    """FISTA momentum with spectral projected gradient steps ("fista_spg").

    One iteration from the iterate x and the (projected) extrapolated point y: the gradient g at y; the projected
    direction d = P(y - a g) - y for the Barzilai-Borwein step a of the y-sequence (as _LoopAwareSPG takes it from
    the x-sequence); backtracking along y + lam d with the non-monotone Armijo test
    f(y + lam d) <= max(f at the last `memory` accepted iterates) + slope lam g.d. Accepted: x <- z = y + lam d and
    FISTA's momentum, the extrapolated point projected onto the feasible set. A search that exhausts its trials
    is a rejection: x stays, the momentum restarts (t = 1, y = x), and the next iteration is a plain spectral
    projected gradient step from x. So every accepted iterate satisfies the non-monotone sufficient-decrease test
    against values of f on the iterates, as in the safeguarded schemes of _LoopAwareFistaBB.
    Stopping: the unit-step projected gradient at y of an accepted step; a rejection reports an infinite error.
    """

    def __post_init__(self):
        super().__post_init__()
        ls = partial(spg_line_search_f, self._fun_without_aux, self.jit, self.ls_unroll)
        self._spg_ls_f = jax.jit(ls, static_argnums=(0,)) if self.jit else ls

    def init_state(self, init_params, hyperparams_prox, *args, **kwargs) -> FistaSPGState:
        del hyperparams_prox
        aux = self.fun(init_params, *args, **kwargs)[1] if self.has_aux else None
        dtype = tree_single_dtype(init_params)
        return FistaSPGState(
            iter_num=jnp.asarray(0), stepsize=jnp.asarray(1.0, dtype=dtype), error=jnp.asarray(jnp.inf, dtype=dtype),
            aux=aux, velocity=init_params, t=jnp.asarray(1.0, dtype=dtype), y_prev=init_params,
            g_prev=tree_zeros_like(init_params), f_hist=jnp.full((self.memory,), -jnp.inf, dtype=dtype),
        )

    def update(self, params, state, hyperparams_prox, *args, **kwargs) -> base.OptStep:
        x, y, t = params, state.velocity, state.t
        dtype = tree_single_dtype(x)
        (f_y, aux), g = self._value_and_grad_with_aux(y, *args, **kwargs)
        unit = tree_sub(self._prox_grad(y, g, 1.0, hyperparams_prox), y)
        s, r = tree_sub(y, state.y_prev), tree_sub(g, state.g_prev)
        sr, ss = tree_vdot(s, r), tree_vdot(s, s)
        spectral = jnp.where(sr > 0, jnp.clip(ss / jnp.where(sr > 0, sr, 1.0), self.step_min, self.step_max),
                             self.step_max)
        unit_inf = jnp.max(jnp.abs(unit))
        first = jnp.clip(1.0 / jnp.where(unit_inf > 0, unit_inf, 1.0), self.step_min, self.step_max)
        step = jnp.where(state.iter_num == 0, first, spectral)
        d = tree_sub(self._prox_grad(y, g, step, hyperparams_prox), y)
        # At the first iteration y = x, so f(y) seeds the history of accepted values.
        hist = jnp.where(state.iter_num == 0, state.f_hist.at[0].set(f_y), state.f_hist)
        f_ref = jnp.max(hist)
        f_tol = self.f_tol_ulps * jnp.finfo(dtype).eps * jnp.maximum(1.0, jnp.abs(f_ref))
        lam, failed, f_z = self._spg_ls_f(
            self.maxls, y, d, f_ref, self.slope * tree_vdot(g, d), f_tol, self.decrease_factor, args, kwargs
        )
        accept = ~failed
        z = tree_add_scalar_mul(y, lam, d)
        next_t = jnp.where(accept, 0.5 * (1 + jnp.sqrt(1 + 4 * t**2)), 1.0)
        extrapolated = self.prox(tree_add_scalar_mul(z, (t - 1) / next_t, tree_sub(z, x)), hyperparams_prox, 1.0)
        next_x = jax.tree_util.tree_map(lambda a, b: jnp.where(accept, a, b), z, x)
        next_y = jax.tree_util.tree_map(lambda a, b: jnp.where(accept, a, b), extrapolated, x)
        next_hist = jnp.where(accept, jnp.roll(hist, 1).at[0].set(f_z), hist)
        error = jnp.where(accept, tree_l2_norm(unit), jnp.inf)
        next_state = FistaSPGState(
            iter_num=state.iter_num + 1, stepsize=jnp.asarray(step, dtype=dtype),
            error=jnp.asarray(error, dtype=dtype), aux=aux, velocity=next_y, t=jnp.asarray(next_t, dtype=dtype),
            y_prev=y, g_prev=g, f_hist=next_hist,
        )
        return base.OptStep(params=next_x, state=next_state)


def carried_backtracking(trial, jit, unroll, maxls, step, decrease_factor):
    """Backtrack on a step (step, step * decrease_factor, ...) until trial(step) -> (point, f_point, insufficient)
    reports sufficient, the test carried in the loop state as in carried_fista_line_search. Returns
    (point, f_point, step used, still insufficient); the last is True only when every trial was rejected."""

    def body(state):
        s = state[2] * decrease_factor
        p, f_p, bad = trial(s)
        return p, f_p, s, bad

    p0, f0, bad0 = trial(step)
    return loop.while_loop(cond_fun=lambda st: st[3], body_fun=body, init_val=(p0, f0, step, bad0),
                           maxiter=maxls, unroll=unroll, jit=jit)


class AGState(NamedTuple):
    """Three-sequence accelerated gradient state; `iter_num` and `error` drive jaxopt's run loop. The iterate
    jaxopt carries (`params`) is the aggregated sequence x^ag."""
    iter_num: Any
    stepsize: Any  # the search's first step for the next iteration
    error: Any
    aux: Any
    z: Any  # the second sequence (x_k in Ghadimi and Lan; z_k in Tseng's notation)


@dataclass(eq=False)
class _LoopAwareAG(_LoopAwareProximalGradient):
    """Accelerated gradient with every point in the feasible set: "ag" and "at".

    Both keep two feasible sequences, the aggregated iterate x^ag (returned) and z, and evaluate the gradient at
    their convex combination m = (1 - a_k) x^ag + a_k z, a_k = 2 / (k + 1). So, unlike FISTA, f is never evaluated
    outside the box, where the multilinear objective has no meaning and grows like a polynomial.

    "ag": algorithm 2 of Ghadimi and Lan, "Accelerated gradient methods for nonconvex nonlinear and stochastic
    programming", Math. Program. 156 (2016), with the step policy of their corollary 2:
        x^ag <- P(m - b g)          (a projected gradient step from m, step b)
        z    <- P(z - (k b / 2) g)
    Their theorem 2 holds for non-convex smooth f over a bounded convex set: the gradient mapping at m falls as
    O(1/N) (and faster if f is convex), and with convex f, f(x^ag) - f* is O(1/N^2). It needs b < 1 / L. Here b
    is found by backtracking until f(x^ag) <= f(m) + g.(x^ag - m) + |x^ag - m|^2 / (4 b), i.e. the quadratic
    upper bound with curvature 1 / (2 b), which matches the corollary's b = 1 / (2 L).
    "at": the Auslender-Teboulle scheme (Tseng's 2008 variant 2), the same with x^ag a convex combination instead
    of a second projection:
        z    <- P(z - (b / a_k) g),   x^ag <- (1 - a_k) x^ag + a_k z
    with b backtracked until f(x^ag) <= f(m) + g.(x^ag - m) + |x^ag - m|^2 / (2 b). Its rate is proved for
    convex f only.
    Step policy (`grow_step`): for "ag" each search starts from the last step used divided by decrease_factor
    (capped at step_max). Ghadimi and Lan take b fixed, or non-decreasing, so a step that shrinks is outside their
    stated conditions. (Our own argument, not theirs: on a bounded set the telescoping sum in their proof stays
    bounded, with constants that depend on the smallest step used.) For "at" the step never grows (each search
    starts from the last step used), as the Auslender-Teboulle argument needs a non-increasing step. Stopping: the gradient mapping at m, |m - P(m - b g)| / b; an exhausted search reports an
    infinite error. Cost per iteration: one value-and-gradient and one evaluation per trial, as FISTA's.
    """

    variant: str = "ag"
    grow_step: bool = True
    step_max: float = 1e3
    f_tol_ulps: float = 8.0

    def init_state(self, init_params, hyperparams_prox, *args, **kwargs) -> AGState:
        del hyperparams_prox
        aux = self.fun(init_params, *args, **kwargs)[1] if self.has_aux else None
        dtype = tree_single_dtype(init_params)
        return AGState(iter_num=jnp.asarray(0), stepsize=jnp.asarray(1.0, dtype=dtype),
                       error=jnp.asarray(jnp.inf, dtype=dtype), aux=aux, z=init_params)

    def update(self, params, state, hyperparams_prox, *args, **kwargs) -> base.OptStep:
        x_ag, z = params, state.z
        dtype = tree_single_dtype(x_ag)
        k = (state.iter_num + 1).astype(dtype)
        a = 2.0 / (k + 1.0)
        m = jax.tree_util.tree_map(lambda p, q: (1 - a) * p + a * q, x_ag, z)
        (f_m, aux), g = self._value_and_grad_with_aux(m, *args, **kwargs)
        f_tol = self.f_tol_ulps * jnp.finfo(dtype).eps * jnp.maximum(1.0, jnp.abs(f_m))
        fun = self._fun_without_aux

        def bound_violated(p, b, curvature_scale):
            d = tree_sub(p, m)
            f_p = fun(p, *args, **kwargs)
            return f_p, f_p > f_m + tree_vdot(g, d) + tree_l2_norm(d, squared=True) / (curvature_scale * b) + f_tol

        if self.variant == "ag":
            def trial(b):
                p = self._prox_grad(m, g, b, hyperparams_prox)
                f_p, bad = bound_violated(p, b, 4.0)
                return p, f_p, bad
        else:
            def trial(b):
                z_new = self._prox_grad(z, g, b / a, hyperparams_prox)
                p = jax.tree_util.tree_map(lambda u, v: (1 - a) * u + a * v, x_ag, z_new)
                f_p, bad = bound_violated(p, b, 2.0)
                return p, f_p, bad

        next_x, _, used, exhausted = carried_backtracking(
            trial, self.jit, self.ls_unroll, self.maxls, state.stepsize, self.decrease_factor
        )
        if self.variant == "ag":
            next_z = self._prox_grad(z, g, k * used / 2.0, hyperparams_prox)
            gm = tree_l2_norm(tree_sub(next_x, m)) / used
        else:
            next_z = self._prox_grad(z, g, used / a, hyperparams_prox)
            gm = tree_l2_norm(tree_sub(self._prox_grad(m, g, used, hyperparams_prox), m)) / used
        error = jnp.where(exhausted, jnp.inf, gm)
        next_state = AGState(
            iter_num=state.iter_num + 1,
            stepsize=jnp.asarray(jnp.minimum(used / self.decrease_factor, self.step_max) if self.grow_step else used,
                                 dtype=dtype),
            error=jnp.asarray(error, dtype=dtype), aux=aux, z=next_z,
        )
        return base.OptStep(params=next_x, state=next_state)


@dataclass(eq=False)
class LoopAwareProjectedGradient(ProjectedGradient):
    """ProjectedGradient with independent outer (`unroll`) and line-search (`ls_unroll`) loop strategies, and the
    update rule `method` (one of PGD_METHODS; None reads AFSAT_PGD)."""

    ls_unroll: bool = False
    method: Optional[str] = None

    def __post_init__(self):
        if getattr(self, "check_projection", False):
            raise ValueError("check_projection wraps the inner solver's update and is not supported here")
        super().__post_init__()
        method = self.method or pgd_method()
        if method not in PGD_METHODS:
            raise ValueError(f"method={method!r}: expected one of {', '.join(PGD_METHODS)}")
        rule = {"spg": _LoopAwareSPG, "fista_bb": _LoopAwareFistaBB, "fista_spg": _LoopAwareFistaSPG,
                "fista_nmbb": partial(_LoopAwareFistaBB, nonmonotone_eta=0.85),
                "ag": partial(_LoopAwareAG, variant="ag"),
                "at": partial(_LoopAwareAG, variant="at", grow_step=False)}.get(method, _LoopAwareProximalGradient)
        self._pg = rule(
            project_extrapolation=method == "fista_proj",
            extrapolation_bound=float(os.environ.get(EXTRAP_BOUND_ENV, "1.0")) if method == "fista_proj" else 1.0,
            fun=self.fun,
            prox=prox.make_prox_from_projection(self.projection),
            value_and_grad=self.value_and_grad,
            has_aux=self.has_aux,
            stepsize=self.stepsize,
            maxiter=self.maxiter,
            maxls=self.maxls,
            tol=self.tol,
            acceleration=self.acceleration and method in ("fista", "fista_proj"),
            decrease_factor=self.decrease_factor,
            verbose=self.verbose,
            implicit_diff=self.implicit_diff,
            jit=self.jit,
            unroll=self.unroll,
            ls_unroll=self.ls_unroll,
            legacy_stop=stop_measure() == "legacy",
        )


@dataclass(eq=False)
class LoopAwareLBFGSB(LBFGSB):
    """LBFGSB with independent outer (`unroll`) and line-search (`ls_unroll`) loop strategies. The rule never
    unrolls its line search; `ls_unroll=True` exists to reproduce jaxopt's coupled behaviour in benchmarks."""

    ls_unroll: bool = False

    def __post_init__(self):
        super().__post_init__()
        fun_with_aux, _, value_and_grad_with_aux = base._make_funs_with_aux(
            fun=self.fun, value_and_grad=self.value_and_grad, has_aux=self.has_aux
        )
        self.run_ls = _setup_linesearch(
            linesearch=self.linesearch,
            fun=fun_with_aux,
            value_and_grad=value_and_grad_with_aux,
            has_aux=True,
            maxlsiter=self.maxls,
            max_stepsize=self.max_stepsize,
            jit=self.jit,
            unroll=self.ls_unroll,
            verbose=max(int(self.verbose) - 1, 0),
        ).run
