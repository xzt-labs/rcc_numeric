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
