#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PROFILE=${1:-quick}
JOBS=${RCC_BUILD_JOBS:-2}
BUILD_DIR=${RCC_BUILD_DIR:-${TMPDIR:-/tmp}/rcc-kernel-optimization-build}
STAMP=$(date +%Y%m%d-%H%M%S)
LOG_DIR=${RCC_BENCH_LOG_DIR:-${TMPDIR:-/tmp}/rcc-kernel-optimization-${STAMP}}

if [ "$PROFILE" != "quick" ]; then
    echo "usage: $0 [quick]" >&2
    exit 2
fi

mkdir -p "$LOG_DIR"

{
    echo "profile=$PROFILE"
    echo "date=$(date -Is)"
    echo "kernel=$(uname -a)"
    if command -v lscpu >/dev/null 2>&1; then lscpu; fi
    if command -v g++ >/dev/null 2>&1; then g++ --version; fi
    cmake --version
} > "$LOG_DIR/environment.txt"

echo "[BUILD] Release benchmark targets"
cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DRCC_BUILD_TESTS=OFF \
    -DRCC_BUILD_BENCHMARKS=ON
cmake --build "$BUILD_DIR" --parallel "$JOBS" --target \
    benchmark_linalg \
    benchmark_matmul_tiling \
    benchmark_matmul_microkernel \
    benchmark_matmul_direct_output_tiling

run_case() {
    name=$1
    shift
    log="$LOG_DIR/$name.log"
    echo "[RUN] $name"
    if "$@" > "$log" 2>&1; then
        cat "$log"
    else
        status=$?
        cat "$log"
        echo "[FAIL] $name (exit $status; log: $log)" >&2
        return "$status"
    fi
}

run_case linalg_all "$BUILD_DIR/benchmark_linalg" --suite all

for shape in "48 64 40" "96 96 80" "160 160 128"; do
    set -- $shape
    m=$1
    k=$2
    n=$3
    tag="${m}x${k}x${n}"

    for tile in 8 16 32; do
        run_case "cache_tiling_${tag}_t${tile}" \
            "$BUILD_DIR/benchmark_matmul_tiling" \
            "$m" "$k" "$n" "$tile" 1 3
        run_case "direct_output_tiling_${tag}_t${tile}" \
            "$BUILD_DIR/benchmark_matmul_direct_output_tiling" \
            "$m" "$k" "$n" "$tile" 1 3
    done

    run_case "microkernel_${tag}" \
        "$BUILD_DIR/benchmark_matmul_microkernel" \
        "$m" "$k" "$n" 1 3
done

echo
echo "Benchmark logs: $LOG_DIR"
echo "Build directory: $BUILD_DIR"
