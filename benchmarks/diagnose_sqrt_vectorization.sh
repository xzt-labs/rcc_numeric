#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rcc-sqrt-diagnostic.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

COMMON_FLAGS=(
    -std=c++17
    -O3
    -DNDEBUG
    -march=native
    -I"$ROOT/include"
)

SOURCE="$ROOT/benchmarks/rcc_sqrt_diagnostic.cpp"
BINARY="$TMP_DIR/rcc_sqrt_diagnostic"

echo "Compiler: $("$CXX" --version | head -n 1)"
echo "Flags: ${COMMON_FLAGS[*]}"
echo
echo "Compiling with GCC vectorization diagnostics..."
"$CXX" "${COMMON_FLAGS[@]}" \
    -fopt-info-vec-all="$TMP_DIR/vectorization.txt" \
    "$SOURCE" -o "$BINARY"

echo
echo "===== GCC VECTORIZATION REPORT (LOOPS + BASIC BLOCKS) ====="
if [[ -s "$TMP_DIR/vectorization.txt" ]]; then
    cat "$TMP_DIR/vectorization.txt"
else
    echo "GCC produced no vectorization diagnostics."
fi

echo
echo "===== ISOLATED SQRT BENCHMARK ====="
"$BINARY"
