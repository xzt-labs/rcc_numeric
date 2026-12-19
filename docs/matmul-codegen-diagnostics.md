#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/.." && pwd)"
CXX="\${CXX:-g++}"
OUT="\${1:-\${ROOT}/matmul-codegen-results}"
SOURCE="\${ROOT}/benchmarks/matmul_codegen_probe.cpp"
command -v "\${CXX}" >/dev/null || { echo "Compiler not found: \${CXX}" >&2; exit 1; }
command -v objdump >/dev/null || { echo "objdump (binutils) is required" >&2; exit 1; }
mkdir -p "\${OUT}"
"\${CXX}" -dumpmachine | grep -Eq 'x86_64|amd64' || { echo "Expected x86-64 GCC target" >&2; exit 1; }
echo "Compiler: $("\${CXX}" --version | head -n 1)"
echo "Target: $("\${CXX}" -dumpmachine)"
for profile in generic native; do
 if [[ "\${profile}" == "generic" ]]; then flags=(-march=x86-64 -mtune=generic); else flags=(-march=native); fi
 echo "===== \${profile} ====="
 "\${CXX}" -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic "\${flags[@]}" \
  -fopt-info-vec-all="\${OUT}/\${profile}.vectorization.txt" -fstack-usage \
  -c "\${SOURCE}" -o "\${OUT}/\${profile}.o"
 objdump -drwC -Mintel "\${OUT}/\${profile}.o" > "\${OUT}/\${profile}.disassembly.txt"
 "\${CXX}" -Q --help=target "\${flags[@]}" > "\${OUT}/\${profile}.target-options.txt"
done
echo "===== Summary (heuristic counts, not proof of spills) ====="
for profile in generic native; do
 asm="\${OUT}/\${profile}.disassembly.txt"
 echo "--- \${profile} ---"
 for reg in xmm ymm zmm; do printf "%s references: " "\${reg}"; grep -Eic "\\\\b\${reg}[0-9]+" "\${asm}" || true; done
 printf "FMA references: "; grep -Eic '\\\\bvfmadd|vfnmadd' "\${asm}" || true
 printf "Stack references: "; grep -Eic '\\\\[(rsp|rbp)([+-]0x[0-9a-f]+)?\\\\]' "\${asm}" || true
done
echo "Inspect *.vectorization.txt, *.disassembly.txt, *.target-options.txt and *.su."
