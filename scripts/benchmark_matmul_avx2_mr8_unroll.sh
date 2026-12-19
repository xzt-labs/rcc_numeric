#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
OUT="${1:-${ROOT}/matmul-mr8-k-unroll-results}"
SOURCE="${ROOT}/benchmarks/matmul_avx2_mr8_unroll.cpp"
command -v "${CXX}" >/dev/null || { echo "Compiler not found: ${CXX}" >&2; exit 1; }
grep -qw avx2 /proc/cpuinfo || { echo "CPU does not advertise AVX2" >&2; exit 1; }
grep -qw fma /proc/cpuinfo || { echo "CPU does not advertise FMA" >&2; exit 1; }
mkdir -p "${OUT}"
echo "Compiler: $("${CXX}" --version | head -n 1)"
"${CXX}" -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -march=native -mavx2 -mfma "${SOURCE}" -o "${OUT}/matmul_avx2_mr8_unroll"
"${OUT}/matmul_avx2_mr8_unroll" | tee "${OUT}/results.txt"
