# Haswell AVX2/FMA matmul experiment

This is an isolated benchmark experiment. It does not change the RCC library
or its production matmul implementation.

## Variants

- benchmark_matmul_strategy_selector: generic -O3 build, scalar rows8_register.
- benchmark_matmul_haswell with --numpy-compatible: the same scalar kernel
  compiled with -O3 -march=haswell -mavx2 -mfma. This isolates the
  compiler/target-flag effect.
- benchmark_matmul_haswell with --numpy-compatible-avx2: explicit AVX2/FMA
  dot-product microkernel. SIMD lanes span the contiguous K dimension of each
  row of A and the corresponding row in the transposed RHS backing storage.

The AVX2 path allocates only the output tensor. It does not pack either input,
allocate scratch buffers, or start worker threads. It accumulates vector lanes
with FMA and reduces them after the K loop; consequently its floating-point
order differs from the scalar reference. The Python driver validates against
NumPy using explicit float32/float64 tolerances.

The Haswell executable requires an AVX2/FMA-capable CPU. It is intended for
Haswell and newer Intel CPUs; do not run it on older hardware. The generic
executable remains portable.

## Build and run on the target ThinkPad

    cd ~/Documents/Codex/ia_workspace/rcc_numeric
    cmake -S . -B /tmp/rcc-haswell-build \
      -DCMAKE_BUILD_TYPE=Release \
      -DRCC_BUILD_TESTS=OFF \
      -DRCC_BUILD_BENCHMARKS=ON
    cmake --build /tmp/rcc-haswell-build \
      --target benchmark_matmul_strategy_selector benchmark_matmul_haswell -j2

    objdump -d -M intel /tmp/rcc-haswell-build/benchmark_matmul_haswell \
      | grep -E -m 20 'vfmadd|ymm[0-9]'

    /tmp/rcc-numpy-venv/bin/python benchmarks/benchmark_matmul_haswell.py \
      --generic-binary /tmp/rcc-haswell-build/benchmark_matmul_strategy_selector \
      --haswell-binary /tmp/rcc-haswell-build/benchmark_matmul_haswell \
      --rounds 9

The benchmark requires NumPy and threadpoolctl in the selected Python
environment. It checks that BLAS is restricted to one thread and aborts if
that cannot be verified. Each case uses deterministic identical inputs and
the same transposed-RHS logical layout. Input construction, output file I/O,
and correctness checks are outside the timed regions; output allocation is
inside. Nine samples are alternated in order and medians plus all samples are
reported.

For a pinned run, pin every command in the same experiment to the same allowed
CPU (for example with taskset -c 2). Do not compare pinned and unpinned
results as if they were the same protocol.

## Interpretation

Report three separate questions:
1. Does -march=haswell improve the scalar kernel over generic -O3?
2. Does the explicit AVX2/FMA kernel improve over the Haswell scalar kernel?
3. How far does it remain from single-thread NumPy/OpenBLAS?

A speedup over RCC's scalar kernel alone is not sufficient for production
adoption. Require repeatable measurements, acceptable numerical error, and
evidence that the generated binary contains the expected AVX2/FMA instructions.
