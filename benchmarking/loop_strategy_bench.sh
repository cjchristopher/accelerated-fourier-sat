#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
#
# Run AFSAT on one instance under every loop strategy (AFSAT_LOOPS), for the "rolled everywhere?" decision.
#
# Usage: bash benchmarking/loop_strategy_bench.sh <instance>            (from the repository root)
#
# Meant to be the `command` of an experiment-manager TOML (experiments/loop_strategy/*.toml): each
# configuration is announced with a REP=<label> line and closed with REP_EXIT_CODE=<n>, which the manager's
# collector files as one entry per configuration, with the run's X- metrics. Summarise the collected JSON with
# benchmarking/loop_strategy_report.py.
#
# Strategies are two letters, outer loop then line search, R = rolled (early exit) and U = unrolled (fixed-length
# scan); "auto" is the batch-size rule (solvers/loop_control.py; it was a smoothed per-batch rule in the
# measurements that chose it). By default PGD runs RR RU UR UU auto
# and L-BFGS-B runs RR UR UU auto (RU is omitted: unrolling its 30-trial zoom search is covered by UU).
# By default one extra PGD run per (batch, tolerance) uses the original evaluator (esp_full) under RR, to compare
# evaluators on this hardware; benchmarking/fe_kernel_bench.py compares evaluators without the solver.
#
# Environment overrides (space-separated lists):
#   LOOP_BATCHES  batch sizes per device          default "16 256"
#   LOOP_TOLS     optimiser tolerances (-q)       default "1e-3 1e-12"
#   LOOP_OPTS     optimisers                      default "pgd lbfgsb"
#   LOOP_SEEDS    seeds, one run each             default "1"
#   LOOP_TIMEOUT  seconds per run                 default 60
#   LOOP_FE       evaluator for the strategy runs default nodes (AFSAT_FE_EVAL)
#   LOOP_FE_EXTRA evaluator for the extra PGD RR run, empty for none   default esp_full
#   LOOP_MODES_PGD     PGD strategies             default "RR RU UR UU auto"
#   LOOP_MODES_LBFGSB  L-BFGS-B strategies        default "RR UR UU auto"
#   LOOP_EXTRA_ARGS  extra afsat.py arguments, word-split, default none. MaxSAT instances (e.g. Parity
#                    Learning with Error, whose XOR systems are inconsistent) need "-u 1e-9": any -u > 0
#                    switches on MaxSAT mode, so the XOR conflict is logged instead of ending the run, and
#                    a threshold this small stops a run only at 0 unsatisfied clauses, so every run uses
#                    its full timeout.

FILE="$1"
if [ -z "$FILE" ] || [ ! -f "$FILE" ]; then
    echo "usage: $0 <instance>   (file not found: '$FILE')" >&2
    exit 2
fi

BATCHES=${LOOP_BATCHES:-"16 256"}
TOLS=${LOOP_TOLS:-"1e-3 1e-12"}
OPTS=${LOOP_OPTS:-"pgd lbfgsb"}
SEEDS=${LOOP_SEEDS:-"1"}
TIMEOUT=${LOOP_TIMEOUT:-60}
EXTRA=${LOOP_EXTRA_ARGS:-}
FE=${LOOP_FE:-nodes}
FE_EXTRA=${LOOP_FE_EXTRA-esp_full}
MODES_PGD=${LOOP_MODES_PGD:-"RR RU UR UU auto"}
MODES_LBFGSB=${LOOP_MODES_LBFGSB:-"RR UR UU auto"}

run() {  # optimiser loops batch tolerance seed evaluator
    echo "REP=opt=$1,loops=$2,batch=$3,tol=$4,seed=$5,fe=$6"
    AFSAT_LOOPS=$2 AFSAT_FE_EVAL=$6 python3 afsat.py -t "$TIMEOUT" -b "$3" -s "$5" -o "$1" -q "$4" \
        -e -w -d INFO --stdout_log --xor_rref $EXTRA "$FILE"
    echo "REP_EXIT_CODE=$?"
    echo "---"
}

for seed in $SEEDS; do
    for batch in $BATCHES; do
        for tol in $TOLS; do
            for opt in $OPTS; do
                if [ "$opt" = "pgd" ]; then modes="$MODES_PGD"; else modes="$MODES_LBFGSB"; fi
                for mode in $modes; do
                    run "$opt" "$mode" "$batch" "$tol" "$seed" "$FE"
                done
                if [ "$opt" = "pgd" ] && [ -n "$FE_EXTRA" ]; then
                    run pgd RR "$batch" "$tol" "$seed" "$FE_EXTRA"
                fi
            done
        done
    done
done
