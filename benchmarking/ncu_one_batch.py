#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
"""
One batched evaluation of AFSAT's objective and gradient inside a CUDA profiler range, for Nsight Compute.

Usage (normally through benchmarking/ncu_sweep.sh):
    ncu --profile-from-start off --metrics ... python benchmarking/ncu_one_batch.py <instance> <batch>

Compilation, XLA autotuning and two warm-up calls run outside the range; cudaProfilerStart/Stop then bracket exactly
one call, so ncu profiles only the kernels of that evaluation. The range is opened through libcudart, which JAX's
CUDA wheels provide.
"""
# ruff: disable[E402]
from __future__ import annotations

import ctypes
import glob
import os
import site
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np

from occupancy_sweep import build


def cudart():
    names = ["libcudart.so", "libcudart.so.12"]
    for d in site.getsitepackages():
        names += glob.glob(os.path.join(d, "nvidia", "cuda_runtime", "lib", "libcudart.so*"))
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise SystemExit("ncu_one_batch: libcudart not found; cannot open a profiler range")


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    path, batch = sys.argv[1], int(sys.argv[2])
    f, n_var = build(path)
    x = jnp.asarray(np.random.default_rng(batch).uniform(-1, 1, (batch, n_var)))
    c = f.lower(x).compile()
    for _ in range(2):
        jax.block_until_ready(c(x))
    rt = cudart()
    rt.cudaProfilerStart()
    jax.block_until_ready(c(x))
    rt.cudaProfilerStop()
    print(f"NCU| profiled {Path(path).name} B={batch}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
