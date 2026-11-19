#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later
#
# One instance of the occupancy study: the timing sweep, then hardware counters at selected batch sizes.
#
# Usage: bash benchmarking/occupancy_job.sh <instance>    (from the repository root; experiment-manager `command`)
#
# The timing sweep runs without the profiler (ncu replays kernels and distorts timing); the counter sweep follows.
# Environment: OCC_BATCHES, OCC_MARGIN (occupancy_sweep.py); NCU_BATCHES, NCU_OUT (ncu_sweep.sh).

FILE="$1"
echo "REP=phase=timing"
python3 benchmarking/occupancy_sweep.py "$FILE"
echo "REP_EXIT_CODE=$?"
echo "---"
echo "REP=phase=counters"
bash benchmarking/ncu_sweep.sh "$FILE"
echo "REP_EXIT_CODE=$?"
echo "---"
