#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
#
# Screen PGD update rules (AFSAT_PGD) on time to first solution, with the AAAI rerun 7 benchmark settings, paired:
# every rule runs every instance from the same seeded starting points (--ffseed). The rules are those of
# benchmarking/pgd_rules/loop_control_all_rules.py, which must be in place as solvers/loop_control.py (see README).
#
# Usage: bash benchmarking/pgd_rules/pgd_rule_screen.sh <out file>   (repository root; PYTHON, RULES, LIMIT override)
# Rerunning with the same out file resumes: pairs already recorded there are skipped.
#
# Per run one line: RULE=<rule> FAMILY=<family> FILE=<instance> TTFS=<s or -> BATCHES=<n> WALL=<s> BEST=<unsat or ->
# Families:
#   card    tests/ffsat_card/hybrid/{150,200,250}, 4 each   -b 64 -r 1 -m uniform            (rerun 7 card arm)
#   ple     tests/ffsat_ple/hybrid/{40,50,60}, 4 each       -b 4096 -r 0 -u 0.25 -m trunc -q 1e-12 (rerun 7 PLE)
#   sudoku  tests/sudoku/sudoku.sl{10..50}.cnf              -b 64 -r 1 -m uniform
#   rand3   tests/random/k3/sat, first 5                    -b 64 -r 1 -m uniform
#   sha     SHA-1 r20 hb10 (no solution expected in the limit; BEST is the fewest unsatisfied clauses seen)
OUT=${1:?usage: $0 <out file>}
PY=${PYTHON:-python3}
RULES=${RULES:-"fista fista_proj pg spg"}
LIMIT=${LIMIT:-60}
FAMILIES=${FAMILIES:-"card ple sudoku rand3 sha"}  # a subset runs only those families
want() { [[ " $FAMILIES " == *" $1 "* ]]; }
export JAX_ENABLE_COMPILATION_CACHE=false
unset AFSAT_LOOPS AFSAT_STOP

CARD="-b 64 -r 1 -e -w -s 0 -d INFO --stdout_log -m uniform --ffseed"
PLE="-b 4096 -r 0 -e -w -s 0 -d INFO --stdout_log -u 0.25 -m trunc -q 1e-12 --ffseed"

run() {  # run <family> <file> <afsat args...>
  local fam=$1 file=$2
  shift 2
  for rule in $RULES; do
    # Resume: a (rule, instance) pair already in the out file is not run again.
    grep -q "^RULE=$rule FAMILY=$fam FILE=$file " "$OUT" 2>/dev/null && continue
    local log
    log=$(AFSAT_PGD=$rule bash benchmarking/timed_run.sh $((2 * LIMIT + 60)) "$PY" afsat.py -t "$LIMIT" "$@" "$file" 2>&1)
    local ttfs batches wall best
    ttfs=$(echo "$log" | grep -oE 'X-TTFS [0-9.e+-]+' | tail -1 | cut -d' ' -f2)
    batches=$(echo "$log" | grep -oE 'X-BATCHES [0-9]+' | tail -1 | cut -d' ' -f2)
    wall=$(echo "$log" | grep -oE 'REP_WALL=[0-9.]+' | cut -d= -f2)
    best=$(echo "$log" | grep -oE 'X-RAWUNSAT .*' | tail -1 | tr -d '[],' | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -n | head -1)
    echo "RULE=$rule FAMILY=$fam FILE=$file TTFS=${ttfs:--} BATCHES=${batches:--} WALL=${wall:--} BEST=${best:--}" | tee -a "$OUT"
  done
}

echo "# $(date) $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) limit ${LIMIT}s rules: $RULES" | tee -a "$OUT"
want card && for n in 150 200 250; do for i in 0 1 2 3; do run card "tests/ffsat_card/hybrid/$n/$i.hybrid" $CARD; done; done
want ple && for n in 40 50 60; do for i in 0 1 2 3; do run ple "tests/ffsat_ple/hybrid/$n/$i.hybrid" $PLE; done; done
want sudoku && for k in 10 20 30 40 50; do run sudoku "tests/sudoku/sudoku.sl$k.cnf" $CARD; done
want rand3 && for f in $(ls tests/random/k3/sat/*.cnf | head -5); do run rand3 "$f" $CARD; done
want sha && run sha tests/sha1/preimage/r20/sha1sat_preimage_r20_hb10_seed123123_xor.cnf -b 16 -r 1 -e -w -s 0 -d INFO --stdout_log -m uniform --ffseed --stats
echo "## done" | tee -a "$OUT"
