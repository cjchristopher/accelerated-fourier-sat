"""Per-iteration cost of AFSAT's PGD descent loop at small batch: how much of it is fixed overhead?

    python benchmarking/loop_overhead.py <instance> [B ...]

Runs Optimiser.run (PGD, 100 iterations, tol 0 so every descent runs to the limit) and reports microseconds per
PGD iteration, alongside the cost of one batched value-and-gradient evaluation called back to back from one
jitted fori_loop (no host involvement between evaluations). Run it under different XLA_FLAGS / AFSAT_LOOPS to see
what the loop structure costs, e.g.

    XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE

`cmdbuf_check.sh` drives exactly that comparison.
"""
import logging
import sys
import time

logging.basicConfig(level=logging.ERROR)
import afsat  # noqa: E402,F401  (repo XLA flags and jax config)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import solvers.optimisers as O  # noqa: E402
from afsat import prepare_problem  # noqa: E402
from samplers import sample_assignments  # noqa: E402
from utils import AFSATConfig  # noqa: E402


def setup(path):
    """AFSAT's production objective for one instance: the sequenced evaluator and verifier, uniform clause weights
    and the variable count. The XOR evaluator is dropped when the RREF projection already satisfies those clauses,
    as build_solver does."""
    cfg = AFSATConfig()
    cfg.runtime_common.n_devices = 1
    prepared, _, _, _ = prepare_problem(path, cfg, prefix_file="")
    objs = prepared.objectives
    w = tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs)
    ev, vf = O.build_eval_verify(objs, False)
    if prepared.xor_rref_meta is not None:
        ev, _ = O.drop_projected_xor_evaluators(objs, ev)
    se, sv = O.seq_eval_verify(ev, vf, xor_rref_meta=prepared.xor_rref_meta)
    return se, sv, w, prepared.n_var


def best_time(f, *a, reps=20, donated=False):
    """The fastest of `reps` calls. `Optimiser.run` donates its starting points (donate_argnums=0 in optimisers.py),
    so with donated the first argument is replaced by a fresh copy for every call, taken outside the timed region."""
    def args():
        return (jax.block_until_ready(jnp.array(a[0])),) + a[1:] if donated else a

    jax.block_until_ready(f(*args()))
    best = float("inf")
    for _ in range(reps):
        this = args()
        s = time.perf_counter()
        jax.block_until_ready(f(*this))
        best = min(best, time.perf_counter() - s)
    return best


path = sys.argv[1]
se, sv, w, n = setup(path)
for B in [int(b) for b in sys.argv[2:]] or [1, 16]:
    x, fv = sample_assignments(jax.random.PRNGKey(0), B, n, "uniform", None)
    fv = jnp.broadcast_to(fv, (B, n))
    opt = O.Optimiser(se, sv, algorithm="pgd", maxiter=100, tol=0.0)
    t_run = best_time(lambda x: opt.run(x, fv, w)[0], x, reps=5, donated=True)
    vg = jax.vmap(jax.value_and_grad(lambda z, f: se(z, f, w)[0]))

    @jax.jit
    def evals(x):  # 100 evaluations back to back, data-dependent so none is elided
        return jax.lax.fori_loop(0, 100, lambda i, z: jnp.clip(z - 1e-9 * vg(z, fv)[1], -1, 1), x)

    t_eval = best_time(evals, x)
    print(f"B={B:5d}  PGD: {1e6 * t_run / 100:8.1f} us/iteration   back-to-back eval: {1e6 * t_eval / 100:8.1f} us/eval   "
          f"ratio {t_run / t_eval:5.2f}", flush=True)
