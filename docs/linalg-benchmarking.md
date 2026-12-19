# Linear algebra benchmark protocol

This benchmark is a target-machine baseline, not a performance claim.

## Build

Configure with benchmarks enabled:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DRCC_BUILD_TESTS=OFF -DRCC_BUILD_BENCHMARKS=ON
cmake --build build-release --target benchmark_linalg -j2
```

Run:

```bash
./build-release/benchmark_linalg
```

## Method

- Inputs are allocated and populated before timed calls.
- Each timed call includes the RCC operation and output allocation.
- Two warmups precede five measured rounds of nine calls.
- The report gives the median of round means and the interquartile range.
- A checksum is computed after the timed interval and accumulated into a printed sink so the results remain observable.
- The benchmark covers float32 and float64, whole-tensor and axis reductions, a transposed/non-contiguous input, and rectangular/square matrix multiplication with contiguous and transposed right operands.

The checksum pass is deliberately outside the timed interval. The benchmark measures public library calls, not isolated machine instructions. Compare runs only on the same machine, compiler, build flags, power mode, and background-load conditions.

## Required comparison procedure

1. Run the benchmark at least three times on an otherwise idle machine and retain the complete output.
2. Use the same build and environment for the candidate implementation.
3. Compare medians and IQRs per case; do not collapse different dtypes or layouts into one headline ratio.
4. Run the full Release suite and Debug + ASan/UBSan suite separately. A benchmark result never substitutes for correctness validation.

No timing results are committed here because this environment cannot execute the benchmark on the target machine.
