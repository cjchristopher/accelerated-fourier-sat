#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
#
# Hardware counters for one batched evaluation at several batch sizes, with Nsight Compute.
#
# Usage: bash benchmarking/ncu_sweep.sh <instance>        (from the repository root; needs `ncu` on PATH)
#
# For each batch size (NCU_BATCHES, default "1 4 16 64 256 1024") this profiles exactly one evaluation
# (benchmarking/ncu_one_batch.py opens the profiler range) and writes one CSV per batch to $NCU_OUT (default
# $FFSAT_RUN_DIR/ncu, else ./ncu_out). Summarise with: python benchmarking/ncu_report.py <csv files>.
#
# Metrics requested, filtered to those this device's ncu supports:
#   gpu__time_duration.sum                              kernel time
#   sm__warps_active.avg.pct_of_peak_sustained_active   achieved occupancy
#   sm__maximum_warps_per_active_cycle_pct              theoretical occupancy
#   sm__throughput.avg.pct_of_peak_sustained_elapsed    SM utilisation
#   dram__throughput.avg.pct_of_peak_sustained_elapsed  DRAM bandwidth utilisation
#   lts__t_sector_hit_rate.pct                          L2 hit rate
#   l1tex__t_sector_hit_rate.pct                        L1 hit rate
#   sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active   fp64 pipe utilisation (if available)
#   launch__grid_size, launch__block_size, launch__registers_per_thread, launch__waves_per_multiprocessor

FILE="$1"
if [ -z "$FILE" ] || [ ! -f "$FILE" ]; then
    echo "usage: $0 <instance>   (file not found: '$FILE')" >&2
    exit 2
fi
command -v ncu > /dev/null || { echo "ncu not found (module load cuda)" >&2; exit 2; }

BATCHES=${NCU_BATCHES:-"1 4 16 64 256 1024"}
OUT=${NCU_OUT:-${FFSAT_RUN_DIR:+$FFSAT_RUN_DIR/ncu}}
OUT=${OUT:-ncu_out}
mkdir -p "$OUT"

WANT="gpu__time_duration.sum sm__warps_active.avg.pct_of_peak_sustained_active sm__maximum_warps_per_active_cycle_pct
sm__throughput.avg.pct_of_peak_sustained_elapsed dram__throughput.avg.pct_of_peak_sustained_elapsed
lts__t_sector_hit_rate.pct l1tex__t_sector_hit_rate.pct sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active
launch__grid_size launch__block_size launch__registers_per_thread launch__waves_per_multiprocessor"
AVAILABLE=$(ncu --query-metrics 2>/dev/null | awk '{print $1}')
METRICS=""
for m in $WANT; do
    base=${m%%.*}
    if echo "$AVAILABLE" | grep -qx "$base" || [[ $base == launch__* ]]; then
        METRICS="$METRICS,$m"
    else
        echo "NCU| metric not available on this device, skipped: $m"
    fi
done
METRICS=${METRICS#,}

name=$(basename "$FILE")
for b in $BATCHES; do
    csv="$OUT/${name}.B${b}.csv"
    echo "NCU| $name B=$b -> $csv"
    ncu --profile-from-start off --metrics "$METRICS" --csv --page raw \
        python3 benchmarking/ncu_one_batch.py "$FILE" "$b" > "$csv" 2> "$OUT/${name}.B${b}.log"
    echo "NCU| exit $? ($(grep -c '^"' "$csv") CSV lines)"
done
