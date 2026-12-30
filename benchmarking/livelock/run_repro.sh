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
