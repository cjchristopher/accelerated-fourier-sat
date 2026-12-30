#!/usr/bin/env bash
# Per-iteration cost of the PGD descent loop with XLA's default command buffers and with device-side loop control
# (WHILE, CONDITIONAL) added, on one instance. Output lines: "CMDBUF=<setting>" then loop_overhead.py's rows
# (us per PGD iteration, us per back-to-back evaluation) for each batch size.
#
#   bash benchmarking/cmdbuf_check.sh <instance> [batch ...]
set -u
f="$1"; shift
batches="${*:-1 16 256}"
here="$(cd "$(dirname "$0")/.." && pwd)"
for setting in default device_loops; do
    case "$setting" in
        default) flags="" ;;
        device_loops) flags="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE" ;;
    esac
    echo "CMDBUF=$setting $(basename "$f")"
    XLA_FLAGS="$flags" PYTHONPATH="$here" \
        python3 "$here/benchmarking/loop_overhead.py" "$f" $batches
done
