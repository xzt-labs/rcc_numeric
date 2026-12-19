# AVX2/FMA matmul microkernel experiment

This benchmark-only experiment compares RCC's current contiguous `i-p-j` loop shape
against explicit AVX2/FMA kernels. It does not change production code or CMake.

- float32: 4 output rows x 8 columns (four YMM accumulators).
- float64: 4 output rows x 4 columns (four YMM accumulators).
- Each B vector is loaded once per reduction step and reused across four rows.
- Incomplete edge tiles use a scalar fallback.
- Both paths use preallocated output buffers and identical compiler flags.
- Timing covers the kernel only; output allocation and input creation are excluded.
- Five rounds, median reported; correctness compares every output against the baseline.
- Shapes: 48x64x40, 96x96x80, 160x160x128, 256x256x256, 384x256x384, 512x512x512.

Run on an AVX2/FMA-capable x86-64 host:

```bash
bash scripts/benchmark_matmul_avx2.sh
```

The script writes the executable and raw results under `matmul-avx2-results/`.
The benchmark compiles both kernels with `-O3 -march=native -mavx2 -mfma`.
This is a host-specific diagnostic, not a portable production implementation.

Interpretation:
- Speedup > 1 means the explicit microkernel was faster in that case.
- Check `max_abs`, `max_rel`, and `checksum_delta`; FMA may change rounding.
- Re-run with CPU otherwise idle before treating small differences as meaningful.
- No production integration should follow unless wins are repeatable across sizes and dtypes.
