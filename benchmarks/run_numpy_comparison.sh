#!/usr/bin/env bash
set -euo pipefail

PROFILE="\${1:-quick}"
if [[ "$PROFILE" != "quick" && "$PROFILE" != "full" ]]; then
    echo "Usage: $0 [quick|full]" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/.." && pwd)"
RCC_BIN="\${RCC_BENCH_BIN:-$ROOT/build-numpy-compare/benchmark_linalg}"
PYTHON_BIN="\${PYTHON_BIN:-python3}"
NUMPY_RUNNER="$ROOT/benchmarks/benchmark_numpy_reductions.py"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_DIR="\${RCC_NUMPY_LOG_DIR:-/tmp/rcc-numpy-comparison-\${PROFILE}-\${STAMP}}"

if [[ ! -x "$RCC_BIN" ]]; then
    echo "RCC benchmark executable not found or not executable: $RCC_BIN" >&2
    echo "Build it using docs/numpy-reduction-benchmarking.md." >&2
    exit 2
fi
if [[ ! -f "$NUMPY_RUNNER" ]]; then
    echo "NumPy runner not found: $NUMPY_RUNNER" >&2
    exit 2
fi
if ! "$PYTHON_BIN" -c 'import numpy' >/dev/null 2>&1; then
    echo "NumPy is not available in $PYTHON_BIN." >&2
    exit 2
fi

mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ -n "\${RCC_BENCH_CPU:-}" ]]; then
    if ! command -v taskset >/dev/null 2>&1; then
        echo "RCC_BENCH_CPU was set but taskset is unavailable." >&2
        exit 2
    fi
    RUNNER=(taskset -c "$RCC_BENCH_CPU")
else
    RUNNER=()
fi

run_logged() {
    local label="$1"
    shift
    local logfile="$LOG_DIR/\${label}.log"
    local status

    echo
    echo "========== $label =========="
    echo "LOG=$logfile"
    set +e
    "\${RUNNER[@]}" "$@" 2>&1 | tee "$logfile"
    status=\${PIPESTATUS[0]}
    set -e
    echo "\${label}_EXIT_CODE=$status"
    return "$status"
}

echo "PROFILE=$PROFILE"
echo "LOG_DIR=$LOG_DIR"
echo "RCC_BIN=$RCC_BIN"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "RCC_BENCH_CPU=\${RCC_BENCH_CPU:-not pinned}"

for repetition in 1 2 3; do
    echo
    echo "################ REPETITION $repetition / 3 ################"
    if (( repetition % 2 == 1 )); then
        if [[ "$PROFILE" == "full" ]]; then
            run_logged "rcc-$repetition" "$RCC_BIN" --suite reductions --full
        else
            run_logged "rcc-$repetition" "$RCC_BIN" --suite reductions
        fi
        run_logged "numpy-$repetition" "$PYTHON_BIN" "$NUMPY_RUNNER" --profile "$PROFILE"
    else
        run_logged "numpy-$repetition" "$PYTHON_BIN" "$NUMPY_RUNNER" --profile "$PROFILE"
        if [[ "$PROFILE" == "full" ]]; then
            run_logged "rcc-$repetition" "$RCC_BIN" --suite reductions --full
        else
            run_logged "rcc-$repetition" "$RCC_BIN" --suite reductions
        fi
    fi
done

echo
echo "ALL_RUNS_COMPLETED"
echo "LOG_DIR=$LOG_DIR"
