# MR8 K-unroll and B-load scheduling experiment

Benchmark-only experiment comparing the existing MR8 AVX2/FMA kernel with K-unroll
factors U=2 and U=4.

- f32 uses MR=8, NR=8; f64 uses MR=8, NR=4.
- Each unrolled iteration loads U consecutive B vectors before consuming them.
- The eight output accumulators remain unchanged; U adds temporary vector pressure.
- A scalar K tail handles reductions not divisible by U.
- Output edges use the same scalar handling as the original MR8 candidate.
- Outputs are preallocated and zeroed outside timed intervals.
- Seven interleaved rounds rotate variant order; medians are reported.
- Correctness is checked against the i-p-j baseline (scaled error <= 1e-5 f32,
  <= 1e-12 f64) and checksum finiteness.
- Shapes include aligned, large, irregular, and tiny cases.
- Diagnostic only; do not integrate without repeated wins and assembly inspection.

Run on an AVX2/FMA-capable x86-64 host:

```bash
bash scripts/benchmark_matmul_avx2_mr8_unroll.sh
```

Inspect the actual benchmark translation unit for YMM spills, code size, and
instruction scheduling before accepting a candidate.
