# Linear algebra benchmark protocol

This benchmark is a target-machine baseline, not a performance claim. It has a quick default profile and an optional full profile.

## Build

Configure with benchmarks enabled:

```bash
cmake -S . -B build-linalg-bench -DCMAKE_BUILD_TYPE=Release -DRCC_BUILD_TESTS=OFF -DRCC_BUILD_BENCHMARKS=ON
cmake --build build-linalg-bench --target benchmark_linalg -j2
```

## Run

The default is a short, progressive run. It prints and flushes a `[ RUN ]` line before each case, then prints that case's measurements immediately after it finishes:

```bash
./build-linalg-bench/benchmark_linalg
```

Run only one suite when isolating a slow area:

```bash
./build-linalg-bench/benchmark_linalg --suite reductions
./build-linalg-bench/benchmark_linalg --suite matmul
```

The larger profile is opt-in:

```bash
./build-linalg-bench/benchmark_linalg --full
./build-linalg-bench/benchmark_linalg --full --suite matmul
```

Capture the full output and preserve the program's exit status when using Bash:

```bash
set -o pipefail
./build-linalg-bench/benchmark_linalg 2>&1 | tee benchmark_linalg_results.txt
echo "EXIT_CODE=$?"
```

## Profiles and method

- Quick (default): one warmup, three rounds, three calls per round; 32x64x32 reduction input and smaller matrix dimensions.
- Full: two warmups, five rounds, nine calls per round; 64x128x64 reduction input and larger matrix dimensions.
- Inputs are allocated and populated before timed calls.
- Each timed call includes the RCC operation and output allocation.
- The report gives the median of round means and the interquartile range.
- A checksum is computed after the timed interval and accumulated into a printed sink so the results remain observable.
- Progress is flushed before each case, so a long case can be identified without waiting for the entire suite.
- The benchmark covers float32 and float64, whole-tensor and axis reductions, a transposed/non-contiguous input, and matrix multiplication with contiguous and transposed right operands.

The checksum pass is deliberately outside the timed interval. The benchmark measures public library calls, not isolated machine instructions. Compare runs only on the same machine, compiler, build flags, power mode, and background-load conditions.

## Required comparison procedure

1. Start with the quick profile to confirm all cases complete and capture the output.
2. Run the full profile only after quick completes; run suites separately if needed.
3. Run each profile at least three times on an otherwise idle machine and retain the complete output.
4. Use the same build and environment for the candidate implementation.
5. Compare medians and IQRs per case; do not collapse different dtypes or layouts into one headline ratio.
6. Run the full Release suite and Debug + ASan/UBSan suite separately. A benchmark result never substitutes for correctness validation.

No timing results are committed here because this environment cannot execute the benchmark on the target machine.
