# AVX2 matmul register-pressure diagnostic

This is a compiler-codegen probe for the benchmark-only MR=4/6/8 AVX2/FMA
microkernels. It does not modify RCC production code and does not benchmark runtime.

## Run

On the AVX2/FMA host:

```bash
bash scripts/inspect_matmul_avx2_register_pressure.sh
```

Optional output directory:

```bash
bash scripts/inspect_matmul_avx2_register_pressure.sh /tmp/rcc-mr-codegen
```

The script builds six isolated symbols (float32/float64 × MR=4/6/8) twice:
- `generic`: `-march=x86-64 -mtune=generic -mavx2 -mfma`
- `native`: `-march=native -mavx2 -mfma`

Both profiles explicitly enable the same AVX2/FMA instruction set. The comparison
therefore focuses on target tuning and any additional features enabled by
`-march=native`, not on AVX2 availability versus a scalar baseline.

## Artifacts

For each profile:
- `*.o`: compiled probe object.
- `*.disassembly.txt`: complete Intel-syntax disassembly.
- `*.vectorization.txt`: GCC vectorization diagnostics.
- `*.target-options.txt`: effective target options.
- `*.su`: GCC per-function static stack-usage report.
- `*.rcc_probe_*.asm`: disassembly isolated to each exported MR/dtype symbol.

The terminal summary reports unique YMM registers referenced, total YMM references,
FMA instruction count, and stack-based memory operand count per symbol.

## Interpretation cautions

- YMM register references are not the same as simultaneously live registers.
  Inspect the inner loop and register lifetimes in the per-symbol assembly.
- A stack reference is not automatically a spill: it may be a saved register,
  stack argument, or other frame access. A spill diagnosis requires examining
  loads/stores inside the hot loop and matching them to live SIMD values.
- Conversely, zero stack references in the hot loop is useful evidence that
  accumulators remain register-resident, but does not prove the entire function
  has no stack traffic.
- The `.su` file reports compiler-estimated frame usage; nonzero frame size
  alone does not establish SIMD spills.
- Confirm that the hot loop contains `vfmadd...` instructions and that the
  expected accumulator vectors are not repeatedly loaded from/stored to memory.
- This is a focused probe of the kernel body. It excludes outer tile traversal
  and scalar edge handling, so it cannot establish end-to-end performance.
- Compiler version and flags are part of the result. Keep them with any report.

## Decision gate

Do not integrate MR8 based only on the benchmark speedups. Review both dtypes and
all three MR variants. If MR8 shows spills in the reduction loop, compare whether
MR6 avoids them and whether that correlates with the measured performance. If
there are no hot-loop spills, the remaining performance differences likely need
to be explained by load/broadcast throughput, dependency chains, instruction
scheduling, cache behavior, and the outer loop—not register pressure alone.
