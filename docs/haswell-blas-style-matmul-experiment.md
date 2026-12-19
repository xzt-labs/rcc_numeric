# Haswell BLAS-style matmul experiment

## Purpose

This benchmark-only experiment changes the multiplication architecture, not just
the tile size. It compares the RCC matmul baseline with a small blocked
implementation inspired by the dataflow used by NumPy's OpenBLAS backend on
Haswell.

No production dispatch or public API is changed.

## Reference path observed in this environment

The benchmark environment reports NumPy 2.5.5 using OpenBLAS 0.3.34,
architecture Haswell, pthreads, one BLAS thread.

NumPy's numpy/_core/src/umath/matmul.c.src:

1. Checks whether the two inputs and output are BLAS-compatible using their
   strides and dimensions.
2. Accepts row-major or column-major-compatible matrices, including a
   transposed view when its strides are suitable.
3. Uses temporary buffers and matrix copies only when an operand or output is
   not BLAS-compatible.
4. Calls cblas_sgemm or cblas_dgemm for ordinary matrix-matrix products.
5. Uses a non-BLAS fallback for unsupported or special cases.

OpenBLAS 0.3.34 kernel/x86_64/KERNEL.HASWELL selects:
- SGEMM: sgemm_kernel_8x4_haswell_2.c
- DGEMM: dgemm_kernel_4x8_haswell.S

Its Level-3 driver (driver/level3/level3.c) loops over N panels, K panels,
and M panels; packs A and B panels; then calls the architecture kernel.
The exact packed formats and assembly are OpenBLAS-specific. This experiment
reproduces the broad organization with independent C++ code; it does not copy
OpenBLAS source.

## What changed relative to RCC experiments #45–#47

### Earlier best kernel: register_dot_2x2

- SIMD lanes represented K positions.
- Four independent vector accumulators represented four dot products.
- Each result required a horizontal reduction after K.
- It did not have a blocked packed-panel macro-kernel.

### Packed-panel experiment #47

- Packed B into [K, block_n], so output columns were contiguous.
- SIMD lanes represented output columns.
- It still processed one output row at a time.
- The same packed B vector was loaded again for each subsequent row.

### This experiment

- SIMD lanes represent contiguous output columns.
- Several output rows are computed together.
- Each loaded B vector is reused across multiple output-row accumulators.
- Accumulators remain in registers for the complete K panel; there is no
  horizontal reduction over K.
- A and B panels are packed once per macro tile and scratch buffers are reused.
- The pack loops traverse each source row/column contiguously before writing the
  transposed panel layout consumed by the microkernel.
- The outer loop order is N panel -> K panel -> M panel, matching the broad
  organization of the OpenBLAS Level-3 driver.
- K is blocked, and later K panels accumulate into the existing output tile.

The RCC microtiles are independent experimental choices, not equivalents of
the OpenBLAS microtile dimensions. The OpenBLAS Haswell configuration selects
an 8x4 SGEMM kernel and a 4x8 DGEMM kernel. RCC currently tests:
- f32: 12 output rows x 8 contiguous columns.
- f64: 12 output rows x 4 contiguous columns.

The commonality is the packed-panel macro-kernel and reuse of operand panels,
not identical register-tile dimensions or instruction scheduling.

## Blocking and memory

The initial fixed block sizes are:
- MC = 60
- NC = 64
- KC = 128

They are intentionally fixed for the first experiment, not swept. With the
reported 256 KiB L2 cache, the two packed panels plus the active C block fit
within the L2 budget for both f32 and f64.

The implementation packs from tensor strides, so the transposed RHS view is
read without materializing a full transposed matrix.

## Timing contract

The C++ timed region includes:
- output allocation;
- both scratch allocations;
- all A-panel packing;
- all B-panel packing;
- every microkernel invocation;
- scalar fringe handling;
- output stores.

The driver:
- verifies OpenBLAS is limited to one thread;
- validates both RCC kernels against NumPy before timing;
- alternates candidate order each round;
- measures NumPy A @ B with output allocation included;
- uses nine rounds by default;
- validates regular, irregular, zero-K, empty-output, and small edge cases.

Input generation, process startup, file serialization, and validation are outside
the timed region for every C++ candidate. The NumPy output allocation remains
inside its measured A @ B call.

## Promotion criteria

This remains an experiment. Do not integrate it into production unless:
1. all numerical and edge validations pass;
2. it beats the current RCC baseline repeatably for both dtypes and the
   representative shapes;
3. the improvement remains when output allocation and all packing costs are
   included;
4. generated assembly confirms the intended register-resident accumulators
   without material spills;
5. the implementation remains understandable and its fringe handling is
   correct.

NumPy is the external performance reference. Matching NumPy is not assumed.


## Stage profiling and assembly inspection

The separate `benchmark_matmul_haswell_stage_profile` target builds the same
kernel with optional internal stage timers. Run it with mode `profile` for a
single f32/f64 shape. It reports the end-to-end timed call on stdout and stage
totals on stderr:

- output allocation;
- scratch allocation;
- A-panel packing;
- B-panel packing;
- full-tile microkernel;
- scalar fringe.

The profile mode is diagnostic only: timer instrumentation adds overhead, so
use the uninstrumented `blas_style` mode for performance comparisons. The
stage values are accumulated only for the measured invocation; warmup counters
are reset.

Example:

```bash
/tmp/rcc-haswell-blas-style-build/benchmark_matmul_haswell_stage_profile \
  profile f32 383 255 383 /tmp/rcc-profile-output.bin
```

For generated assembly, compile the benchmark with assembly output enabled or
disassemble the optimized object:

```bash
objdump -d -C -Mintel \
  /tmp/rcc-haswell-blas-style-build/CMakeFiles/benchmark_matmul_haswell_blas_style.dir/benchmarks/benchmark_matmul_haswell_blas_style.cpp.o \
  > /tmp/rcc-haswell-blas-style.asm
grep -nE 'microkernel_12x8|microkernel_12x4|ymm|vmov|vfmadd|rsp|rbp' \
  /tmp/rcc-haswell-blas-style.asm | head -240
```

Inspect the hot loop for stack loads/stores involving accumulator values, not
merely any use of the stack in function prologues or output handling. Confirm
the compiler did not spill the intended vector accumulators. The source-level
profile does not split output stores from the microkernel stores; those stores
are included in the microkernel stage. Allocation and panel packing are timed
separately.
