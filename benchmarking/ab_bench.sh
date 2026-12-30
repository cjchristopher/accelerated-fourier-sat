#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
#
# Run AFSAT on one instance under named solver configurations, for an old-versus-new comparison.
#
# Usage: bash benchmarking/ab_bench.sh <instance>            (from the repository root)
#
# Meant to be the `command` of an experiment-manager TOML: each run is announced with a REP=<label> line and
# closed with REP_EXIT_CODE=<n>, which the manager's collector files as one entry per run, with the run's X-
# metrics. Summarise the collected JSON with benchmarking/ab_report.py.
#
# Configurations:
#   old   original evaluator kernel, single padded XOR projector block, all loops rolled
#         (AFSAT_FE_EVAL=esp_full AFSAT_XOR_PROJECTOR=padded AFSAT_LOOPS=RR)
#   new   the defaults: folded node-form evaluator with OR/NAE closed forms, bucketed XOR projector, loops by
#         batch size (PGD's line search unrolled from 1024 points per device)
#   esp   as new, with the folded original evaluator (AFSAT_FE_EVAL=esp): the solver-level esp vs nodes check
#
# Environment overrides (space-separated lists):
#   AB_CONFIGS   configurations              default "old new esp"
#   AB_BATCHES   batch sizes per device      default "16 256"
#   AB_OPTS      optimisers                  default "pgd lbfgsb"
#   AB_SEEDS     seeds, one run each         default "1"
#   AB_TOL       optimiser tolerance (-q)    default 1e-3
#   AB_TIMEOUT   seconds per run             default 60
#   AB_EXTRA_ARGS  extra afsat.py arguments, word-split, default none. MaxSAT instances (e.g. Parity Learning
#                  with Error, whose XOR systems are inconsistent) need "-u 1e-9".

FILE="$1"
if [ -z "$FILE" ] || [ ! -f "$FILE" ]; then
    echo "usage: $0 <instance>   (file not found: '$FILE')" >&2
    exit 2
fi

CONFIGS=${AB_CONFIGS:-"old new esp"}
BATCHES=${AB_BATCHES:-"16 256"}
OPTS=${AB_OPTS:-"pgd lbfgsb"}
SEEDS=${AB_SEEDS:-"1"}
TOL=${AB_TOL:-1e-3}
TIMEOUT=${AB_TIMEOUT:-60}
EXTRA=${AB_EXTRA_ARGS:-}

config_env() {  # configuration name -> environment assignments
    case "$1" in
        old) echo "AFSAT_FE_EVAL=esp_full AFSAT_XOR_PROJECTOR=padded AFSAT_LOOPS=RR" ;;
        new) echo "" ;;
        esp) echo "AFSAT_FE_EVAL=esp" ;;
        *) echo "unknown configuration '$1' (old, new, esp)" >&2; return 1 ;;
    esac
}

for config in $CONFIGS; do config_env "$config" > /dev/null || exit 2; done

for seed in $SEEDS; do
    for batch in $BATCHES; do
        for opt in $OPTS; do
            for config in $CONFIGS; do
                echo "REP=cfg=$config,opt=$opt,batch=$batch,tol=$TOL,seed=$seed"
                # shellcheck disable=SC2046
                env $(config_env "$config") python3 afsat.py -t "$TIMEOUT" -b "$batch" -s "$seed" -o "$opt" \
                    -q "$TOL" -e -w -d INFO --stdout_log --xor_rref $EXTRA "$FILE"
                echo "REP_EXIT_CODE=$?"
                echo "---"
            done
        done
    done
done
