#!/usr/bin/env bash
# Run one solver invocation under benchmark conditions shared by every solver in the AFSAT / FastFourierSAT comparison:
#   - JAX's persistent compilation cache off, so every run starts cold and no run depends on what an earlier run
#     (or another job on the same node or directory) left behind;
#   - a hard time limit, so a run that hangs costs one repetition, not the rest of its job;
#   - end-to-end wall time (process start to exit: interpreter start-up, imports, parsing, preprocessing,
#     compilation, warm-up and search) printed as REP_WALL=<seconds>; REP_TIMEOUT=1 if the limit killed the run.
# The solver's exit status is passed through.
#
#   bash benchmarking/timed_run.sh <limit seconds> <command ...>
set -u
limit="$1"
shift
export JAX_ENABLE_COMPILATION_CACHE=false
t0=$(date +%s.%N)
timeout "$limit" "$@"
rc=$?
t1=$(date +%s.%N)
echo "REP_WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')"
[ "$rc" -eq 124 ] && echo "REP_TIMEOUT=1"
exit "$rc"
