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

This first stage isolates a register microkernel with N-axis SIMD. It is not
yet cache blocking or packing. Compare it independently with the previous
K-axis AVX2 kernel, Haswell scalar, generic RCC, and single-thread OpenBLAS.
Do not promote based on one machine or one shape. Require repeatable gains
for both dtypes, numerical acceptance, and later cache-blocking experiments.
