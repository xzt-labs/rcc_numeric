#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUTPUT="${TMPDIR:-/tmp}/rcc_numeric_benchmark_matmul"

g++ -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$ROOT/include" \
    "$ROOT/benchmarks/benchmark_matmul.cpp" \
    -o "$OUTPUT"

"$OUTPUT"
