#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
Kernel-only timing of AFSAT's objective under different evaluator configurations, on real instances.

Usage:
    python benchmarking/fe_kernel_bench.py <instance> [...]

Times AFSAT's full objective and gradient (vmapped value_and_grad over a batch, the call PGD makes every
iteration; including the XOR projection on instances that have one) under each configuration, with no solver
around it: no line search, no convergence, no reweighting, so the numbers isolate the evaluator. For each
(instance, batch) it prints milliseconds per call and the ratio to the first configuration, the minimum over
repeated calls after a warm-up. Also reports the largest difference in objective from the default
configuration ("nodes"), which is exact at every clause length.

A configuration is an AFSAT_FE_EVAL mode (fe_spectrum.py: esp, spec, nodes, each folded by default or
"_full"), optionally followed by "+noclosed" (AFSAT_FE_CLOSED=0: OR/NAE objectives through the transform
too) and "+padded" (AFSAT_XOR_PROJECTOR=padded: the XOR projector's single padded row block). The default
list steps from the original code to the current default one change at a time:
  esp_full+padded         original kernel, padded projector (the code before these changes)
  esp+noclosed+padded     + folded frequencies
  esp+padded              + OR/NAE closed forms
  esp                     + bucketed XOR projector
  nodes                   + node form: the current default

Alongside each timing it reports what this machine's XLA compiler produced for that kernel (the executable
that was timed): estimated flops and bytes accessed (XLA's cost model), temporary memory, and the number of
fused GPU kernels in the optimised program.

Environment:
    FE_BATCHES   batch sizes                      default "16 256 2048"
    FE_MODES     configurations to time           default: the five above
    FE_DUMP_HLO  directory: also write each compiled program's optimised HLO there (<instance>.<mode>.B<n>.hlo)

Output lines start with "FE|" (readable table) and "X-FE-..." (picked up by the experiment manager's
collector). Out-of-memory at a batch size is reported and that batch is skipped.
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

BATCHES = [int(b) for b in os.environ.get("FE_BATCHES", "16 256 2048").split()]
MODES = os.environ.get("FE_MODES", "esp_full+padded esp+noclosed+padded esp+padded esp nodes").split()
REFERENCE = "nodes"


def configure(config: str) -> None:
    """Set the environment for one configuration: <AFSAT_FE_EVAL mode>[+noclosed][+padded]."""
    mode, *flags = config.split("+")
    if set(flags) - {"noclosed", "padded"}:
        raise ValueError(f"unknown configuration {config!r}: flags are +noclosed and +padded")
    os.environ["AFSAT_FE_EVAL"] = mode
    os.environ["AFSAT_FE_CLOSED"] = "0" if "noclosed" in flags else "1"
    os.environ["AFSAT_XOR_PROJECTOR"] = "padded" if "padded" in flags else "bucketed"


def compile_stats(compiled) -> dict:
    """XLA's own estimates for one compiled executable."""
    cost = compiled.cost_analysis()
    cost = cost[0] if isinstance(cost, list) else (cost or {})
    mem = compiled.memory_analysis()
    hlo = compiled.as_text()
    return {
        "gflop": cost.get("flops", float("nan")) / 1e9,
        "gbytes": cost.get("bytes accessed", float("nan")) / 1e9,
        "temp_mb": (mem.temp_size_in_bytes / 1e6) if mem else float("nan"),
        "fusions": hlo.count(" fusion("),
        "hlo": hlo,
    }


def timeit(f, x, budget: float = 1.5) -> float:
    jax.block_until_ready(f(x))
    t_end = time.perf_counter() + 1.0  # hold the GPU busy first (clock/P-state warm-up)
    while time.perf_counter() < t_end:
        jax.block_until_ready(f(x))
    best, t0 = float("inf"), time.perf_counter()
    while time.perf_counter() - t0 < budget:
        s = time.perf_counter()
        jax.block_until_ready(f(x))
        best = min(best, time.perf_counter() - s)
    return best * 1e3


def bench(path: str) -> None:
    cfg = AFSATConfig()
    cfg.runtime_common.n_devices = 1
    cfg.runtime_common.unsat_thresh = 1e-9  # MaxSAT mode: instances with inconsistent XOR systems still load
    prepared, _, _, _ = prepare_problem(path, cfg, prefix_file="")
    objs = prepared.objectives
    name = Path(path).name
    kmax = max(o.clauses.lits.shape[1] for o in objs)
    weights = tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs)
    fixed = jnp.zeros((prepared.n_var,), bool)
    print(f"FE| {name}: {prepared.n_var} vars, {len(objs)} objectives, longest clause {kmax}, "
          f"device {jax.devices()[0].device_kind}", flush=True)
    fns = {}
    for mode in MODES:
        configure(mode)
        ev, vf = O.build_eval_verify(objs, False)
        if prepared.xor_rref_meta is not None:  # as afsat.py: only the projector may own the XOR clauses
            ev, _ = O.drop_projected_xor_evaluators(objs, ev)
        se, _ = O.seq_eval_verify(ev, vf, xor_rref_meta=prepared.xor_rref_meta)
        fns[mode] = jax.jit(jax.vmap(jax.value_and_grad(lambda z, se=se: se(z, fixed, weights)[0])))
    for var in ("AFSAT_FE_EVAL", "AFSAT_FE_CLOSED", "AFSAT_XOR_PROJECTOR"):
        os.environ.pop(var, None)
    dump = os.environ.get("FE_DUMP_HLO")
    if dump:
        os.makedirs(dump, exist_ok=True)
    rng = np.random.default_rng(0)
    for batch in BATCHES:
        x = jnp.asarray(rng.uniform(-1, 1, (batch, prepared.n_var)))
        times, values, stats = {}, {}, {}
        for mode in MODES:
            try:
                compiled = fns[mode].lower(x).compile()  # compiled once; this exact executable is timed
                stats[mode] = compile_stats(compiled)
                times[mode] = timeit(compiled, x)
                values[mode] = np.asarray(compiled(x)[0])
                if dump:
                    Path(dump, f"{name}.{mode}.B{batch}.hlo").write_text(stats[mode]["hlo"])
            except Exception as e:  # noqa: BLE001  (OOM surfaces as XlaRuntimeError)
                times[mode] = float("nan")
                print(f"FE| {name} B={batch} {mode}: failed ({type(e).__name__}: {str(e)[:80]})", flush=True)
        base = times.get(MODES[0], float("nan"))
        cells = " ".join(f"{m}={times[m]:.3f}ms({times[m] / base:.2f})" for m in MODES)
        ref = values.get(REFERENCE)
        agree = (f"max |f - f_{REFERENCE}| {max(float(np.max(np.abs(v - ref))) for v in values.values()):.1e}"
                 if ref is not None and len(values) > 1 else "")
        print(f"FE| {name} B={batch}: {cells}  {agree}", flush=True)
        for m in MODES:
            if m in stats:
                st = stats[m]
                print(f"FE|   {m:20} compiled: {st['gflop']:8.3f} GFLOP, {st['gbytes']:8.3f} GB accessed, "
                      f"temp {st['temp_mb']:8.1f} MB, {st['fusions']:3d} fused kernels; "
                      f"achieved {st['gflop'] / times[m] * 1e3:7.1f} GFLOP/s, {st['gbytes'] / times[m] * 1e3:7.1f} GB/s",
                      flush=True)
                print(f"X-FESTATS-{m}-B{batch} ms={times[m]:.4f} gflop={st['gflop']:.4f} gbytes={st['gbytes']:.4f} "
                      f"temp_mb={st['temp_mb']:.1f} fusions={st['fusions']}", flush=True)
            print(f"X-FE-{m}-B{batch} {times[m]:.4f}", flush=True)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    for path in sys.argv[1:]:
        bench(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
