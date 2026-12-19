# AVX2/FMA microkernel row-tile sweep

Benchmark-only follow-up to the 4-row experiment. It compares the same contiguous
`i-p-j` baseline against explicit AVX2/FMA kernels with row tile sizes MR=4, 6, 8.

- float32 uses NR=8 (one 256-bit vector); float64 uses NR=4.
- Each loaded B vector is reused across MR output rows.
- Candidate accumulators are held in fixed-size SIMD register storage; larger MR may
  increase register pressure or cause spills. Inspect generated assembly before drawing
  conclusions about register allocation. The benchmark is intended to expose that trade-off.
- Incomplete row/column tiles use scalar edge handling.
- Outputs are preallocated; output clearing is outside the timed interval.
- Seven rounds are interleaved with rotating variant order to reduce systematic
  execution-order and thermal bias; medians are reported.
- Correctness compares every candidate output with the baseline and reports
  max absolute error, a scaled error metric (denominator is at least 1.0), and
  checksum delta. The scaled metric is deliberately not labelled true relative error,
  since values near zero make conventional relative error unstable.
- Shapes include aligned cases (48x64x40, 96x96x80, 160x160x128, 256x256x256,
384x256x384, 512x512x512) and tail cases (53x67x43, 17x19x13) to exercise
both incomplete row tiles and incomplete SIMD column vectors, plus a tiny case
(3x5x7) where no full MR row tile is available.

Run on an AVX2/FMA-capable x86-64 host:

```bash
bash scripts/benchmark_matmul_avx2_variants.sh
```

This is a host-specific diagnostic, not a portable production implementation.
No candidate should be integrated unless it wins repeatably across relevant shapes
and dtypes and generated assembly confirms acceptable register use.
