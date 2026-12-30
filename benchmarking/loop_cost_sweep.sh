#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
#
# Run benchmarking/loop_cost_probe.py over the loop-rule instance set, sequentially, each run time-limited.
#
# Usage: bash benchmarking/loop_cost_sweep.sh <out file> [root of the instance set]      (from the repository root)
#
# The root defaults to tests/ (laptop layout). On Gadi pass the directory holding mixed/ and sha/, and set
# PLE_ROOT to the Parity_Learning_w_Error/hybrid directory. HLO_DIR, if set, is passed to the probe as --hlo-dir.
# PYTHON overrides the interpreter.
OUT=${1:?usage: $0 <out file> [instance root]}
ROOT=${2:-tests}
PY=${PYTHON:-python3}
HLO=${HLO_DIR:+--hlo-dir $HLO_DIR}
export JAX_ENABLE_COMPILATION_CACHE=false
unset AFSAT_LOOPS

if [ "$ROOT" = tests ]; then
  CARD=tests/ffsat_card/hybrid/150/0.hybrid
  SUDOKU=tests/sudoku_cnf_10.hybrid
  RAMSEY=tests/ramsey/ramsey3_16.hybrid
  RAND=tests/random/k3/sat/unif-k3-r4.25-v450-c1912-S1279599478-02.SAT.shuffled.cnf
  SHA=tests/sha1/preimage/r20/sha1sat_preimage_r20_hb10_seed123123_xor.cnf
  PLE40=tests/ffsat_ple/hybrid/40/0.hybrid
  PLE60=tests/ffsat_ple/hybrid/60/0.hybrid
else
  CARD=$(ls "$ROOT"/mixed/card_* | head -1)
  SUDOKU=$(ls "$ROOT"/mixed/sudoku* | head -1)
  RAMSEY=$(ls "$ROOT"/mixed/ramsey* | head -1)
  RAND=$(ls "$ROOT"/mixed/unif-k3* | head -1)
  SHA=$(ls "$ROOT"/sha/*r20* | head -1)
  PLE40=${PLE_ROOT:?set PLE_ROOT}/40/0.hybrid
  PLE60=$PLE_ROOT/60/0.hybrid
fi

run() {  # run <limit s> <probe arguments...>
  local limit=$1
  shift
  echo "## $*" | tee -a "$OUT"
  timeout "$limit" "$PY" benchmarking/loop_cost_probe.py "$@" $HLO 2>&1 | grep -E "^#|^B=|Error" | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" = 124 ] && echo "TIMEOUT after $limit s" | tee -a "$OUT"
}

echo "# $(date) $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)" | tee -a "$OUT"
B="16 64 256 1024 4096"
run 1800 "$CARD" --batches $B
run 1800 "$SUDOKU" --batches $B
run 1800 "$RAMSEY" --batches $B
run 1800 "$RAND" --batches $B
run 1800 "$PLE40" --batches $B -u 1e-9 --tol 1e-12
run 1800 "$PLE40" --batches $B -u 1e-9 --tol 1e-3
run 1800 "$PLE60" --batches $B -u 1e-9 --tol 1e-12
run 2400 "$SHA" --batches 16 64 256 1024 --repeats 1
echo "## done" | tee -a "$OUT"
