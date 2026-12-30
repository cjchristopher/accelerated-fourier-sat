**Title:** `vmap` of `lax.while_loop` can hang on GPU: the batched predicate is evaluated twice per iteration, and XLA may round the two copies differently

### Description

Under `vmap`, a `lax.while_loop` whose predicate becomes batched is lowered with the predicate evaluated twice per iteration (`_while_lowering` in `jax/_src/lax/control_flow/loops.py`, unchanged between 0.11.2 and 0.12.0.1):

1. in the condition region, reduced with `reduce_or` over the batch, to decide whether to run another iteration;
2. again in the body (name stack `body_pred`), to select which lanes take the new carry (`_pred_bcast_select_hlo`).

The lowering assumes the two evaluations agree bit for bit. On GPU they need not. XLA compiles them as separate fusions, and its fusion autotuner (on by default) can emit one with Triton and the other with the native emitter, which sum in different orders.

If, for some lane, the condition's copy is `True` while the body's copy is `False`, that lane's carry is never updated. The condition's copy therefore stays `True`, and the loop never terminates. A bounded counter in the predicate does not help, because the counter lives in the frozen carry. The same function without `vmap` cannot hang this way, since its predicate is evaluated once per iteration.

This happens whenever a lane's predicate is within rounding of its threshold, which is routine in optimisation code that tests a sufficient-decrease condition in `cond_fun`. JAXopt's FISTA line search (`jaxopt._src.proximal_gradient.fista_line_search`) evaluates `f(next_x)` in `cond_fun` and compares it with an absolute `eps`. When the projected step is zero, which is common at converged points of a box-constrained problem, the test reduces to the sign of `f(x) - f(x)`.

Our vmapped solver hung intermittently on JAX 0.11.2 and 0.12.0.1 until we carried the test in the loop state. We did not see it on 0.7.x or on CPU.

This is the same class of problem as #40564 (fixed by #40578 for the `max`/`min` JVP rule): JAX assuming that two evaluations of one expression in a compiled program are bitwise equal.

### Reproducer

`repro_while.py`:

```python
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
```

The autotuner's choice depends on its timings, so the driver script below proceeds in three stages:
1. As the control, it runs with the autotuner off.
2. It compiles in fresh processes until one hangs.
3. It replays that compile's autotuning choices, through `--xla_gpu_per_fusion_autotune_cache_dir`, to show that it hangs every time.

On another GPU it may need more compiles (`MAX_TRIES`) or other shapes (`CONFIGS` in the script).

<details>
<summary><code>run_repro.sh</code></summary>

```bash
#!/usr/bin/env bash
# Driver for repro_while.py: a vmapped lax.while_loop that finishes in about a millisecond, or never.
#
#   ./run_repro.sh                  (PYTHON, TIMEOUT, MAX_TRIES and OUT override the defaults below)
#
# 1. Fusion autotuner off: several fresh processes; every one finishes.
# 2. Default flags: fresh processes (each compiles anew, and the fusion autotuner's choices are timing-based, so
#    they can differ between compiles) until one hangs. Each process keeps its autotuning choices in its own
#    --xla_gpu_per_fusion_autotune_cache_dir. A healthy run takes about 1 ms after compiling, so a process still
#    running after TIMEOUT s is hung; the GPU utilisation is sampled, then it is killed.
# 3. The hanging compile's autotuning choices replayed in fresh processes: it hangs every time.
# The optimised HLO of every compile is kept in $OUT/hlo_*.txt.
set -u
PYTHON=${PYTHON:-python3}
TIMEOUT=${TIMEOUT:-60}
MAX_TRIES=${MAX_TRIES:-24}
OUT=${OUT:-$(mktemp -d -t jax_while_repro.XXXX)}
HERE=$(cd "$(dirname "$0")" && pwd)
REPRO=$HERE/repro_while.py
CONFIGS=("1024 23 1" "1024 23 0" "4096 23 1" "1024 23 2")  # batch, clauses, seed; cycled in phase 2
mkdir -p "$OUT"
export JAX_ENABLE_COMPILATION_CACHE=false  # every process compiles

echo "output in $OUT"
"$PYTHON" -c "import jax, jaxlib; print('jax', jax.__version__, 'jaxlib', jaxlib.__version__)"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader

# run <label> <xla flags> <batch> <clauses> <seed>: one fresh process; prints its outcome. Sets HUNG.
run() {
  local label=$1 flags=$2
  shift 2
  local log=$OUT/$label.log
  XLA_FLAGS="$flags" DUMP=$OUT/hlo_$label.txt "$PYTHON" "$REPRO" "$@" >"$log" 2>&1 &
  local pid=$! t=0
  while kill -0 $pid 2>/dev/null && [ $t -lt "$TIMEOUT" ]; do sleep 1; t=$((t + 1)); done
  local triton
  triton=$(grep -o 'Triton fusions: [0-9]*' "$log")
  if kill -0 $pid 2>/dev/null; then
    HUNG=1
    local util
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1)
    kill -9 $pid 2>/dev/null
    wait $pid 2>/dev/null
    echo "  $label (B K seed = $*): ${triton:-not compiled}; HUNG, still running after ${TIMEOUT} s (GPU utilisation $util), killed"
  else
    wait $pid
    HUNG=0
    echo "  $label (B K seed = $*): ${triton}; $(grep -o 'REPRO-DONE.*' "$log" || tail -1 "$log")"
  fi
}

echo "== 1. --xla_gpu_experimental_enable_fusion_autotuner=false"
for k in 1 2 3 4 5; do
  run "off_$k" "--xla_gpu_experimental_enable_fusion_autotuner=false" ${CONFIGS[$(((k - 1) % ${#CONFIGS[@]}))]}
done

echo "== 2. default flags, fresh compiles until one hangs (at most $MAX_TRIES)"
found=""
for k in $(seq 1 "$MAX_TRIES"); do
  cfg=${CONFIGS[$(((k - 1) % ${#CONFIGS[@]}))]}
  rm -rf "$OUT/cache_$k"
  mkdir -p "$OUT/cache_$k"
  run "default_$k" "--xla_gpu_per_fusion_autotune_cache_dir=$OUT/cache_$k" $cfg
  if [ $HUNG -eq 1 ]; then found=$k; found_cfg=$cfg; break; fi
done
if [ -z "$found" ]; then
  echo "no hang in $MAX_TRIES compiles on this GPU; try a larger MAX_TRIES"
  exit 1
fi

echo "== 3. compile $found's autotuning choices replayed (fresh processes, copies of its cache)"
for k in 1 2 3; do
  rm -rf "$OUT/replay_cache_$k"
  cp -r "$OUT/cache_$found" "$OUT/replay_cache_$k"
  run "replay_$k" "--xla_gpu_per_fusion_autotune_cache_dir=$OUT/replay_cache_$k" $found_cfg
done
echo "hanging compile's HLO: $OUT/hlo_default_$found.txt"
```

</details>

### Output (JAX 0.12.0.1, RTX 2000 Ada laptop GPU)

```
jax 0.12.0.1 jaxlib 0.12.0.1
NVIDIA RTX 2000 Ada Generation Laptop GPU, 570.211.01, 8.9
== 1. --xla_gpu_experimental_enable_fusion_autotuner=false
  off_1 (B K seed = 1024 23 1): Triton fusions: 0; REPRO-DONE B=1024 K=23 seed=1: 0.002 s, max line-search count 0, lanes advanced 0, mean f 4.88
  off_2 (B K seed = 1024 23 0): Triton fusions: 0; REPRO-DONE B=1024 K=23 seed=0: 0.001 s, max line-search count 0, lanes advanced 0, mean f 5.16
  off_3 (B K seed = 4096 23 1): Triton fusions: 0; REPRO-DONE B=4096 K=23 seed=1: 0.001 s, max line-search count 0, lanes advanced 0, mean f 4.86
  off_4 (B K seed = 1024 23 2): Triton fusions: 0; REPRO-DONE B=1024 K=23 seed=2: 0.001 s, max line-search count 0, lanes advanced 0, mean f 5.02
  off_5 (B K seed = 1024 23 1): Triton fusions: 0; REPRO-DONE B=1024 K=23 seed=1: 0.001 s, max line-search count 0, lanes advanced 0, mean f 4.88
== 2. default flags, fresh compiles until one hangs (at most 24)
  default_1 (B K seed = 1024 23 1): Triton fusions: 3; HUNG, still running after 60 s (GPU utilisation 87 %), killed
== 3. compile 1's autotuning choices replayed (fresh processes, copies of its cache)
  replay_1 (B K seed = 1024 23 1): Triton fusions: 3; HUNG, still running after 60 s (GPU utilisation 87 %), killed
  replay_2 (B K seed = 1024 23 1): Triton fusions: 3; HUNG, still running after 60 s (GPU utilisation 87 %), killed
  replay_3 (B K seed = 1024 23 1): Triton fusions: 3; HUNG, still running after 60 s (GPU utilisation 88 %), killed
```

On JAX 0.11.2 the same configuration hung in 1 of 4 fresh compiles, and its pinned choices hung 3 times out of 3. Compiles that finished had the condition's predicate fusion emitted natively.

### HLO of the hanging compile (0.12.0.1, metadata trimmed)

Loop condition. The predicate and the `reduce_or` are both Triton fusions:

```
%region_5.9 (arg_tuple.3: (s64[1024], f64[1024], f64[1024,40], f64[1024])) -> pred[] {
  ...
  %loop_multiply_fusion.1 = f64[23,1024]{1,0} fusion(...), kind=kLoop, calls=%fused_multiply.1
  %loop_and_fusion = pred[1024]{0} fusion(...), kind=kCustom, calls=%fused_and
      # "kind":"__triton", num_warps 2, output tile 32
  ROOT %input_reduce_fusion = pred[] fusion(%loop_and_fusion), kind=kCustom, calls=%fused_reduce
      # "kind":"__triton"
}

%fused_and (param_0: f64[1024], param_1: f64[1024], param_2: s64[1024], param_3: f64[23,1024]) -> pred[1024] {
  %le = pred[1024] compare(%param_2, broadcast(s64[] 14)), direction=LE
  %reduce_sum = f64[1024] reduce(%param_3, f64[] 0), dimensions={0}, to_apply=%add
  %mul.49 = f64[1024] multiply(%reduce_sum, broadcast(f64[] 30))
  %multiply.3 = f64[1024] multiply(%mul.49, broadcast(f64[] 0.043478260869565216))
  %sub = f64[1024] subtract(%multiply.3, %param_1)
  %mul.50 = f64[1024] multiply(%param_0, %sub)
  %gt = pred[1024] compare(%mul.50, broadcast(f64[] 2.2204460492503131e-16)), direction=GT
  ROOT %and = pred[1024] and(%le, %gt)
}
```

Loop body. The second copy of the predicate (op names `while/body_pred/...`) is fused natively with the select:

```
%region_2.5 (...) -> (s64[1024], f64[1024], f64[1024,40], f64[1024]) {
  %loop_multiply_fusion = f64[23,1024]{1,0} fusion(...), kind=kLoop, calls=%fused_multiply
  %loop_select_fusion = (s64[1024], f64[1024]) fusion(...), kind=kLoop, calls=%fused_select
  ...
}

%fused_select (param_0: s64[1024], param_1: f64[1024], param_2: f64[1024], param_3: f64[23,1024]) -> (s64[1024], f64[1024]) {
  %le = pred[1024] compare(%param_0, broadcast(s64[] 14)), direction=LE
  %reduce_sum = f64[1024] reduce(%param_3, f64[] 0), dimensions={0}, to_apply=%add
  %mul.29 = f64[1024] multiply(%reduce_sum, broadcast(f64[] 30))
  %multiply.1 = f64[1024] multiply(%mul.29, broadcast(f64[] 0.043478260869565216))
  %sub = f64[1024] subtract(%multiply.1, %param_2)
  %mul.30 = f64[1024] multiply(%param_1, %sub)
  %gt = pred[1024] compare(%mul.30, broadcast(f64[] 2.2204460492503131e-16)), direction=GT
  %and = pred[1024] and(%le, %gt)
  %i_next = s64[1024] select(%and, add(%param_0, broadcast(s64[] 1)), %param_0)
  %s_next = f64[1024] select(%and, multiply(%param_1, broadcast(f64[] 0.5)), %param_1)
  ROOT %tuple = (s64[1024], f64[1024]) tuple(%i_next, %s_next)
}
```

The two fusions are the same computation, op for op, including the `reduce_sum` over the 23 clause terms; they differ only in the emitter.

The copies can also diverge without Triton. On a V100 (sm_70, where XLA emits no Triton fusions) running JAXopt's line search, the condition's copy of the objective's final per-lane sum was fused into one reduction kernel together with the compare and the `reduce_or`. The body's copy was a standalone row reduction. One predicate was again computed by two different reduction kernels, so turning the autotuner off does not by itself make the copies agree.

### Possible fix

Evaluate a batched predicate once per iteration and carry it, so the condition region only reduces a stored value:

```
pred = cond(z0)
while reduce_or(pred):            # condition region: reads the carried predicate
    z = select(pred, body(z), z)
    pred = pred & cond(z)         # a lane that has stopped stays stopped, as now
```

This keeps today's semantics, since a stopped lane's state is frozen and its predicate stays false. A carried flag cannot disagree with itself, and the predicate is evaluated once per iteration instead of twice.

### Workarounds

- Carry the predicate in the loop state yourself: compute the test in `body_fun` and have `cond_fun` return the stored flag. This is what we did for JAXopt's line search. It also halves the objective evaluations per trial under `vmap`.
- `--xla_gpu_experimental_enable_fusion_autotuner=false` prevents the Triton/native split in this reproducer, but not other ways the two copies can be compiled differently (above).

### System info

```
jax:    0.12.0.1
jaxlib: 0.12.0.1
numpy:  2.5.4
python: 3.12.7
device: NVIDIA RTX 2000 Ada Generation Laptop GPU (compute capability 8.9), driver 570.211.01, CUDA 12.8
OS:     Linux 6.14 (x86_64)
```
