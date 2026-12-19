# Haswell 2xN AVX2/FMA microkernel experiment

Isolated benchmark only; no production RCC code changes.

This experiment changes the SIMD axis. Instead of vectorizing K and horizontally
reducing one output at a time, it vectorizes output columns N and keeps two
independent output rows in vector accumulators. The transposed RHS backing
layout makes each RHS column contiguous in K, so values for adjacent output
columns are gathered as scalar loads and assembled into one SIMD vector per K
step. This deliberately avoids packing and scratch allocations in the first
measurement.

- float32: 2 rows x 8 columns (two YMM accumulators).
- float64: 2 rows x 4 columns (two YMM accumulators).
- AVX2/FMA only; single-thread.
- Output allocation is inside the timed interval.
- No input creation, file I/O, or correctness check is timed.
- NumPy/OpenBLAS is verified to use one BLAS thread.
- The Python driver checks numerical tolerances against NumPy.

## Build

    cmake -S . -B /tmp/rcc-haswell-build -DCMAKE_BUILD_TYPE=Release -DRCC_BUILD_TESTS=OFF -DRCC_BUILD_BENCHMARKS=ON
    cmake --build /tmp/rcc-haswell-build --target benchmark_matmul_strategy_selector benchmark_matmul_haswell benchmark_matmul_haswell_microkernel -j2

## Run

    /tmp/rcc-numpy-venv/bin/python benchmarks/benchmark_matmul_haswell_microkernel.py \
      --generic-binary /tmp/rcc-haswell-build/benchmark_matmul_strategy_selector \
      --haswell-binary /tmp/rcc-haswell-build/benchmark_matmul_haswell \
      --microkernel-binary /tmp/rcc-haswell-build/benchmark_matmul_haswell_microkernel \
      --rounds 9

## Interpretation

Two variants are measured:
- `--run`: original lane-array assembly baseline (known to be slow).
- `--run-register`: AVX2 gather loads RHS lanes directly from memory; two
  vector accumulators remain live and results are stored directly. It uses no
  explicit lane arrays or temporary vector assembly in the K loop. AVX2
  gather indices are checked to fit signed 32-bit offsets.

The register-gather variant removes explicit stack temporaries from the
algorithm, but this does not guarantee the compiler emits zero stack traffic.
Inspect generated assembly for spills and measure it. Gather instructions may
themselves be expensive; this is an isolated hypothesis, not an assumed
optimization.

Compare it independently with the original microkernel, previous K-axis AVX2,
Haswell scalar, generic RCC, and single-thread OpenBLAS. Do not promote based
on one machine or one shape. Require repeatable gains for both dtypes,
numerical acceptance, and later cache-blocking experiments.


## Follow-up: 2x2 register dot-product tile

The follow-up candidate computes a 2x2 output tile (four dot products) at once.
It vectorizes K, uses contiguous AVX2 loads from A and the transposed-B backing
store, and reuses each loaded A vector across two output columns and each B
vector across two output rows. Four independent vector accumulators remain
live; horizontal reduction occurs once per output after the K loop. The scalar
tail handles K values not divisible by the SIMD width.

Unlike the gather experiment, this candidate uses no gather instructions and
does not assemble SIMD lanes through temporary arrays. It remains benchmark-only.
The comparison driver reports it separately as \`register_dot_2x2\`.


## Follow-up: irregular dimensions, tails, and empty cases

The comparison driver now includes two non-multiple shapes in its repeated
performance set: 383x255x383 and 385x257x385. These exercise odd M/N tiles and
the scalar K tail for both AVX2 widths. Tiny and degenerate correctness-only
cases are also checked for both dtypes:

- 1x1x1, 1x7x9, 3x9x7, 5x1x3
- 2x0x3 (zero reduction length; output must be zero-filled)
- 2x3x0, 0x3x2, and 0x0x0 (empty output)

The empty-output path returns before deriving data pointers. The K=0 path
explicitly zero-fills the allocated output. Empty outputs are not written
through a potentially null data pointer. These are correctness checks, not
timing comparisons; process startup dominates such small cases.

The default driver runs the irregular performance cases and edge checks.
Use `--skip-edge-cases` only when intentionally omitting the tiny/empty
correctness pass.

## Assembly inspection on the Haswell host

Build the Release benchmark, then inspect the actual binary used for the
measurements:

```bash
objdump -d -C /tmp/rcc-haswell-build/benchmark_matmul_haswell_microkernel \
  > /tmp/rcc-haswell-microkernel.asm
nm -C /tmp/rcc-haswell-build/benchmark_matmul_haswell_microkernel \
  | grep 'microkernel_2x2_dot'
grep -n -A180 -B8 'microkernel_2x2_dot<float>' \
  /tmp/rcc-haswell-microkernel.asm
grep -n -A180 -B8 'microkernel_2x2_dot<double>' \
  /tmp/rcc-haswell-microkernel.asm
```

If optimization inlines the template and no standalone symbol remains, inspect
the disassembly of the corresponding `run<float>` / `run<double>` instantiation
instead. In the K loop, look specifically for accumulator values being stored
to and reloaded from stack slots on each iteration. Stack-frame setup, saved
callee registers, loop counters, and output-address bookkeeping are not by
themselves accumulator spills. AVX2 FMA instructions should be visible, but
their presence alone does not prove the accumulators stay in registers.
