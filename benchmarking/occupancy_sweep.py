#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Where does the batched evaluation saturate the device? Timing sweep of AFSAT's objective and gradient over batch size.

Usage:
    python benchmarking/occupancy_sweep.py <instance> [...]

For each batch size (OCC_BATCHES, default "1 2 4 8 16 32 64 128 256 512 1024 2048") this times the vmapped
value_and_grad of the default configuration (minimum over repeated calls after a warm-up, as fe_kernel_bench.py)
and reports the time per point, XLA's cost estimates per point (flops, bytes accessed), and temporary memory. The
saturation batch is the smallest batch whose time per point is within OCC_MARGIN (default 0.15) of the best; it is
also reported as work per streaming multiprocessor, B * flops_per_point / SM count, the quantity that the
occupancy hypothesis (report, section 9) predicts to be roughly constant across instances and devices.

Output: "OCC|" lines (readable) and "X-OCC-..." lines (experiment-manager metrics). An out-of-memory batch ends the
sweep for that instance.
"""
# ruff: disable[E402]
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.ERROR)

import afsat  # noqa: F401  (repo JAX config: x64)
import jax
import jax.numpy as jnp
import numpy as np

import solvers.optimisers as O
from afsat import prepare_problem
from utils import AFSATConfig

BATCHES = [int(b) for b in os.environ.get("OCC_BATCHES", "1 2 4 8 16 32 64 128 256 512 1024 2048").split()]
MARGIN = float(os.environ.get("OCC_MARGIN", "0.15"))


def timeit(f, x, budget: float = 1.0) -> float:
    jax.block_until_ready(f(x))
    t_end = time.perf_counter() + 1.0  # hold the GPU busy first (clock/P-state warm-up)
    while time.perf_counter() < t_end:
        jax.block_until_ready(f(x))
    best, t0 = float("inf"), time.perf_counter()
    while time.perf_counter() - t0 < budget:
        s = time.perf_counter()
        jax.block_until_ready(f(x))
        best = min(best, time.perf_counter() - s)
    return best


def build(path: str):
    """The jitted batched objective and gradient of the default configuration, as afsat.py builds it."""
    cfg = AFSATConfig()
    cfg.runtime_common.n_devices = 1
    cfg.runtime_common.unsat_thresh = 1e-9  # MaxSAT mode: instances with inconsistent XOR systems still load
    prepared, _, _, _ = prepare_problem(path, cfg, prefix_file="")
    objs = prepared.objectives
    weights = tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs)
    fixed = jnp.zeros((prepared.n_var,), bool)
    ev, vf = O.build_eval_verify(objs, False)
    if prepared.xor_rref_meta is not None:  # as afsat.py: only the projector may own the XOR clauses
        ev, _ = O.drop_projected_xor_evaluators(objs, ev)
    se, _ = O.seq_eval_verify(ev, vf, xor_rref_meta=prepared.xor_rref_meta)
    f = jax.jit(jax.vmap(jax.value_and_grad(lambda z: se(z, fixed, weights)[0])))
    return f, prepared.n_var


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    dev = jax.devices()[0]
    sm = getattr(dev, "core_count", None) or 0
    print(f"OCC| device {dev.device_kind}, SMs {sm or 'unknown'}", flush=True)
    for path in sys.argv[1:]:
        name = Path(path).name
        f, n_var = build(path)
        rows = []
        for b in BATCHES:
            x = jnp.asarray(np.random.default_rng(b).uniform(-1, 1, (b, n_var)))
            try:
                c = f.lower(x).compile()
                cost = c.cost_analysis()
                cost = cost[0] if isinstance(cost, list) else (cost or {})
                t = timeit(c, x)
            except Exception as e:  # noqa: BLE001  (OOM surfaces as XlaRuntimeError)
                print(f"OCC| {name} B={b}: failed ({type(e).__name__}); sweep stopped", flush=True)
                break
            row = (b, 1e6 * t / b, cost.get("flops", float("nan")) / b, cost.get("bytes accessed", float("nan")) / b,
                   c.memory_analysis().temp_size_in_bytes / 1e6)
            rows.append(row)
            print(f"OCC| {name} B={b:5d}: {row[1]:9.2f} us/point  {row[2] / 1e6:9.4f} MFLOP/point  "
                  f"{row[3] / 1e6:9.4f} MB/point  temp {row[4]:9.1f} MB", flush=True)
            print(f"X-OCC-{name}-B{b} us_per_point={row[1]:.4f} mflop_per_point={row[2] / 1e6:.6f} "
                  f"mb_per_point={row[3] / 1e6:.6f} temp_mb={row[4]:.2f}", flush=True)
        if not rows:
            continue
        best = min(r[1] for r in rows)
        sat = next(r for r in rows if r[1] <= (1 + MARGIN) * best)
        per_sm = f"{sat[0] * sat[2] / sm / 1e6:.3f} MFLOP/SM, {sat[0] * sat[3] / sm / 1e6:.3f} MB/SM" if sm else "n/a"
        print(f"OCC| {name}: best {best:.2f} us/point; saturates at B={sat[0]} (within {MARGIN:.0%}): {per_sm}",
              flush=True)
        print(f"X-OCCSAT-{name} batch={sat[0]} us_per_point={sat[1]:.4f} sm={sm} "
              f"mflop_per_sm={(sat[0] * sat[2] / sm / 1e6) if sm else float('nan'):.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
