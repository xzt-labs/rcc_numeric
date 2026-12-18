# RCC layout benchmark — 2026-12-18

## Execution context

- Repository: `xzt-labs/rcc_numeric`
- Benchmark branch: `bench/iterator-layout-baseline-2026-12-18`
- User machine: ThinkPad Edge E440, Intel Core i5-4200M, Ubuntu, CPU-only.
- Benchmark command: `python3 benchmarks/compare_layout_numpy.py`
- Method: operation plus result allocation; 2 warmups and median of 7 repetitions.
- RCC compiler flags: `-std=c++17 -O3 -DNDEBUG -march=native`.
- NumPy threading environment: OMP, OpenBLAS, MKL and NumExpr limited to one thread.
- Important limitation: this is one local run. Compiler version, NumPy version and machine load/frequency were not included in the captured output. Treat these values as an initial baseline, not a universal performance claim.

## Results

Times are microseconds. RCC/NumPy above 1 means NumPy was faster.

| dtype | shape | operation | RCC us | NumPy us | RCC/NumPy |
|---|---:|---|---:|---:|---:|
| float32 | 128x128 | add_row_broadcast | 2725.02 | 21.97 | 124.04x |
| float32 | 128x128 | add_outer_broadcast | 3111.20 | 28.33 | 109.82x |
| float32 | 128x128 | sqrt_transpose | 1515.30 | 17.09 | 88.65x |
| float32 | 128x128 | multiply_scalar | 6.08 | 14.08 | 0.43x |
| float32 | 512x512 | add_row_broadcast | 42688.56 | 274.60 | 155.45x |
| float32 | 512x512 | add_outer_broadcast | 41639.89 | 248.17 | 167.79x |
| float32 | 512x512 | sqrt_transpose | 26348.96 | 178.71 | 147.44x |
| float32 | 512x512 | multiply_scalar | 132.06 | 199.47 | 0.66x |
| float64 | 128x128 | add_row_broadcast | 3021.17 | 33.66 | 89.75x |
| float64 | 128x128 | add_outer_broadcast | 2660.14 | 38.16 | 69.72x |
| float64 | 128x128 | sqrt_transpose | 1493.02 | 45.79 | 32.61x |
| float64 | 128x128 | multiply_scalar | 12.44 | 12.78 | 0.97x |
| float64 | 512x512 | add_row_broadcast | 47519.55 | 632.82 | 75.09x |
| float64 | 512x512 | add_outer_broadcast | 41913.18 | 588.98 | 71.16x |
| float64 | 512x512 | sqrt_transpose | 30215.88 | 693.35 | 43.58x |
| float64 | 512x512 | multiply_scalar | 755.45 | 477.94 | 1.58x |

## Initial interpretation

The measured gap is concentrated in non-contiguous/general iteration paths:

- Binary broadcasting falls back to per-element index reconstruction and checked indexed access.
- Unary operations over transposed views also reconstruct multidimensional indices and use checked indexed access.
- Contiguous scalar multiplication uses a direct pointer loop and is substantially closer to NumPy; float32 is faster in this run.

Inspection of `include/rcc/operations.hpp` confirms that the general binary path calls `unravel_index`, `broadcast_index` twice, and `Tensor::at` for both inputs and the output for every element. The non-contiguous unary path calls `unravel_index` and `Tensor::at` per element.

This supports implementing a prepared iteration plan with effective element strides and incremental offsets. It does not yet prove the size of the improvement achievable by that design.

## Next validation

1. Preserve this baseline unchanged.
2. Implement and test the iterator plan independently before migrating operations.
3. Compare before/after with the same script, compiler flags and machine conditions.
4. Add repeated benchmark runs and record compiler/NumPy versions and system load for stronger reproducibility.
5. Preserve IEEE-754 behavior and existing integer overflow checks; do not enable global fast-math flags.
