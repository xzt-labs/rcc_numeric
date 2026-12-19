#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
OUT="${1:-${ROOT}/matmul-avx2-register-results}"
SOURCE="${ROOT}/benchmarks/matmul_avx2_register_probe.cpp"

command -v "${CXX}" >/dev/null || { echo "Compiler not found: ${CXX}" >&2; exit 1; }
command -v objdump >/dev/null || { echo "objdump (binutils) is required" >&2; exit 1; }
target="$("${CXX}" -dumpmachine)"
[[ "${target}" =~ (x86_64|amd64) ]] || { echo "Expected x86-64 compiler target, got: ${target}" >&2; exit 1; }

mkdir -p "${OUT}"
echo "Compiler: $(" ${CXX}" --version | head -n 1)"
echo "Target: ${target}"
echo "Probe: ${SOURCE}"
echo "Both profiles enable AVX2/FMA; generic vs native changes tuning/available native features."

for profile in generic native; do
    if [[ "${profile}" == "generic" ]]; then
        flags=(-march=x86-64 -mtune=generic -mavx2 -mfma)
    else
        flags=(-march=native -mavx2 -mfma)
    fi

    echo "===== compile ${profile} ====="
    "${CXX}" -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic "${flags[@]}" \
        -fopt-info-vec-all="${OUT}/${profile}.vectorization.txt" \
        -fstack-usage -c "${SOURCE}" -o "${OUT}/${profile}.o"
    objdump -d -Mintel "${OUT}/${profile}.o" > "${OUT}/${profile}.disassembly.txt"
    "${CXX}" -Q --help=target "${flags[@]}" > "${OUT}/${profile}.target-options.txt"
done

symbols=(
    rcc_probe_f32_mr4 rcc_probe_f32_mr6 rcc_probe_f32_mr8
    rcc_probe_f64_mr4 rcc_probe_f64_mr6 rcc_probe_f64_mr8
)

echo "===== per-symbol summary ====="
for profile in generic native; do
    echo "--- ${profile} ---"
    for symbol in "${symbols[@]}"; do
        asm="${OUT}/${profile}.${symbol}.asm"
        objdump -d -Mintel --disassemble="${symbol}" "${OUT}/${profile}.o" > "${asm}"
        ymm_unique="$(grep -Eio '\\bymm[0-9]+' "${asm}" | sort -u | wc -l)"
        ymm_refs="$(grep -Eio '\\bymm[0-9]+' "${asm}" | wc -l)"
        fma="$(grep -Eic '\\bvfmadd' "${asm}" || true)"
        stack_mem="$(grep -Eic '\\[(rsp|rbp)([+-][^]]*)?\\]' "${asm}" || true)"
        stack_bytes="see .su"
        echo "${symbol}: ymm_unique=${ymm_unique} ymm_refs=${ymm_refs} fma_insns=${fma} stack_mem_operands=${stack_mem} stack_frame=${stack_bytes}"
    done
    echo "Stack usage details: ${OUT}/${profile}.su"
done

echo "Artifacts: ${OUT}"
echo "Review per-symbol .asm files; aggregate counts are indicators, not proof of spills."
