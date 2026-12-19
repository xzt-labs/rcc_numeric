# RCC kernel optimization suite

This runner performs a controlled, single-threaded Release comparison of the
current production kernels against existing benchmark-only matmul candidates.
It does not modify production code or use host-specific compiler flags.

## Run

From the repository root, after checking out the prepared-iteration/matmul
development branch:

```bash
sh benchmarks/run_kernel_optimization_suite.sh
```

The quick profile runs:

- `benchmark_linalg --suite all`: reductions and matmul, contiguous and
  transposed RHS, float32 and float64.
- Cache-tiling candidates with tiles 8, 16 and 32.
- Direct-output-tiling candidates with tiles 8, 16 and 32.
- Multi-output microkernel widths 1, 2, 4, 8 and 16.

It covers 48x64x40, 96x96x80 and 160x160x128. Each candidate uses one warmup
and three interleaved rounds; this is a screening profile, not final evidence.
Repeat promising cases with more warmups/rounds before changing production.

## Output and reproducibility

- Release build defaults to `/tmp/rcc-kernel-optimization-build`.
- Logs default to a timestamped `/tmp/rcc-kernel-optimization-*` directory.
- `RCC_BUILD_DIR`, `RCC_BUILD_JOBS`, and `RCC_BENCH_LOG_DIR` can override
  those paths/settings.
- The environment log records CPU, kernel, compiler and CMake information.
- Input generation and checksums are outside timed regions where the individual
  benchmark specifies that policy; output allocation remains timed.

Run on an otherwise idle machine. Do not compare runs with different compiler
flags, CPU power modes, thermal conditions, or background load. The script
keeps all experiments separate; no candidate is promoted to production unless
it wins repeatably across sizes and both floating-point dtypes and passes the
full correctness/sanitizer suite.
