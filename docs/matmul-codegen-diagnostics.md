# Matmul compiler code-generation diagnostics

This diagnostic investigates why multi-output experiments did not scale
consistently. It changes no production code and does not claim a faster kernel.

## Questions

1. Does GCC vectorize the contiguous inner-column loop of the current
   `i-p-j` matmul fast path?
2. Does generated code change with `-march=native` versus generic x86-64?
3. Do multi-output widths 4, 8 and 16 generate packed SIMD operations?
4. Does increasing width increase stack traffic or code size in a way
   consistent with register pressure?

The noinline floating-point probes reproduce the loop shapes of the production
`i-p-j` path and the earlier multi-output candidate. They are code-generation
proxies, not a substitute for inspecting the instantiated production template.
They omit RCC checked-arithmetic wrappers and tensor allocation.

## Run on the target machine

```bash
chmod +x scripts/inspect_matmul_codegen.sh
./scripts/inspect_matmul_codegen.sh
```

The script uses installed GCC and binutils; it does not install packages,
change compiler defaults, alter the system, or modify production code. Set
`CXX=g++-13` if needed. An optional first argument selects the output folder.

It compiles twice:

- `generic`: `-O3 -march=x86-64 -mtune=generic`
- `native`: `-O3 -march=native`

Outputs include object files, Intel-syntax disassembly, GCC vectorization
reports, effective target options, and stack-usage reports.

## Interpretation

- In the vectorization report, inspect whether the inner loop in
  `matmul_ikj` was vectorized and the reported vector width.
- In each `rcc_probe_*` disassembly symbol, packed operations such as
  `addps/mulps`, `addpd/mulpd`, or AVX equivalents indicate SIMD arithmetic.
  Scalar `ss`/`sd` operations alone indicate scalar arithmetic in that
  instruction sequence.
- `vfmadd*` indicates fused multiply-add. Availability and use depend on
  target flags and compiler decisions.
- Compare widths 4/8/16 for packed operations, stack traffic and code size.
  A stack reference alone is not proof of a register spill; it may be an
  intentional array access. Inspect the function and its `.su` entry together.
- A vectorization "missed" message is not automatically a problem:
  dependencies, floating-point semantics, trip counts and profitability matter.

Summary counts are navigation aids only. They count register-name and
stack-reference appearances in the complete disassembly, not executed
instructions or proven spills.

## Limitations

Current CMake benchmark targets use `-O3` without `-march=native`. This
diagnostic tests CPU-specific code generation without silently changing normal
build flags. The probes omit checked integer arithmetic, non-contiguous
layouts, batched matmul, threading and tensor allocation. The production
fast path also zero-initializes output before accumulation.

Do not promote `-march=native` project-wide based only on this report: it can
reduce binary portability. If it produces materially better code, next run a
controlled end-to-end benchmark of actual RCC matmul under both build profiles,
then correctness and portability checks.
