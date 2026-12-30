"""Minimal reproducer: a vmapped lax.while_loop whose predicate is a floating-point test at a stationary point.

JAX lowers a while loop with a batched predicate by evaluating the predicate twice: reduce_or(pred) in the loop
condition, and pred again in the body to select which lanes advance. If XLA compiles the two copies differently
(for example the condition's sum with Triton and the body's with the native emitter, as XLA's fusion autotuner
may choose), the summation order differs, and a lane whose test sits within rounding of its threshold can be
'running' in the condition but 'done' in the body. That lane never advances its counter, so the loop never exits.

The predicate mirrors JAXopt's FISTA line search at a zero step: s * (f(y) - f0) > eps, with f0 = f(y) computed
outside the loop and |f| ~ 5 (one ulp ~ 9e-16 > eps). With both copies compiled alike, no lane enters the loop.

    python repro_while.py <batch> [n_clauses] [seed]     (DUMP=<file> writes the optimised HLO first)

On an RTX 2000 Ada laptop GPU with JAX 0.11.2 and 0.12.0.1, B=1024 K=23 seed=1 hangs in some fresh compiles;
with the autotuner's choices pinned (--xla_gpu_per_fusion_autotune_cache_dir) to a hanging compile, it hangs every
time. run_repro.sh drives this.
"""
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

B = int(sys.argv[1])
K = int(sys.argv[2]) if len(sys.argv) > 2 else 23
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
N, J = 40, 21
rng = np.random.default_rng(seed)
idx = jnp.asarray(rng.integers(0, N, size=(K, J)))
A = jnp.asarray(rng.uniform(0.5, 1.5, size=(K, J)))
w = jnp.asarray(rng.uniform(0.5, 1.5, size=(K,)))
EPS = float(jnp.finfo(jnp.float64).eps)


def f(x):  # one scalar per lane: a sum over K clause terms
    return jnp.sum(w * jnp.prod(1.0 - A * x[idx] ** 2 / 4.0, axis=1)) * 30.0 / K


def lane(y):
    f0 = f(y)

    def cond(st):
        i, s = st
        return (i <= 14) & (s * (f(y) - f0) > EPS)

    def body(st):
        i, s = st
        return i + 1, s * 0.5

    return jax.lax.while_loop(cond, body, (jnp.asarray(0), jnp.asarray(1.0)))[0], f0


run = jax.jit(jax.vmap(lane))
y = jnp.asarray(rng.uniform(-1, 1, size=(B, N)))
compiled = run.lower(y).compile()
text = compiled.as_text() or ""
if os.environ.get("DUMP"):
    with open(os.environ["DUMP"], "w") as fh:
        fh.write(text)
n_triton = text.count('"kind":"__triton"')
print(f"compiled (Triton fusions: {n_triton}); running", flush=True)
t = time.perf_counter()
i, f0 = jax.block_until_ready(compiled(y))
print(f"REPRO-DONE B={B} K={K} seed={seed}: {time.perf_counter() - t:.3f} s, max line-search count {int(i.max())}, "
      f"lanes advanced {int((i > 0).sum())}, mean f {float(f0.mean()):.2f}", flush=True)
