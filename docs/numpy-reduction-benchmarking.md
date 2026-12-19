# RCC Numeric vs NumPy reduction benchmark

This protocol compares the public reduction APIs on the same host using
identically generated float32/float64 inputs. It is a measurement harness, not
a claim that either implementation is universally faster.

## What is compared

The NumPy runner mirrors the 14 cases in
`benchmarks/benchmark_linalg.cpp --suite reductions` for both dtypes:

- full sum, mean, population variance, population standard deviation, min, max;
- axis reductions on axes 0, 1, and 2;
- reductions over a transposed, non-contiguous view.

The input shape and values match the RCC benchmark:
`((i % 101) - 50) / 51.0`, cast to float32 or float64, in C row-major order.
The transposed view is `transpose(2, 1, 0)`. NumPy variance and standard
deviation use `ddof=0`, matching population statistics.

## Fairness and interpretation

Both runners allocate output values during the timed operation, perform the
same warmup and round counts, and compute the checksum after timing. The
checksum traverses output values in the same order and uses the same weighting.

The primary comparison is public-API-to-public-API:
- RCC is called from optimized C++;
- NumPy is called from Python.

Consequently, Python dispatch overhead is included on the NumPy side. This is
intentional for an end-user API comparison, but it is not a pure kernel-only
comparison. Do not describe the result as isolated native-kernel performance.
A separate native binding would be required to isolate NumPy's C-level kernel
from Python dispatch without changing the compared interface.

The NumPy runner pins common numerical runtime thread settings to one worker.
RCC reduction execution is single-threaded in this benchmark. Run both
programs sequentially on an otherwise idle machine, under the same power mode
and thermal conditions. Avoid running other CPU-heavy tasks.

## Build and run

Build the RCC candidate in Release mode with the existing benchmark enabled:

```bash
cmake -S . -B build-numpy-compare \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DRCC_BUILD_BENCHMARKS=ON \
  -DRCC_BUILD_TESTS=OFF \
  -DRCC_WARNINGS_AS_ERRORS=ON
cmake --build build-numpy-compare --target benchmark_linalg -j2
```

Check NumPy is available in the Python environment that will run the test:

```bash
python3 -c 'import numpy; print(numpy.__version__)'
```

Quick profile (one warmup, three rounds, three calls per round):

```bash
./build-numpy-compare/benchmark_linalg --suite reductions
python3 benchmarks/benchmark_numpy_reductions.py --profile quick
```

Full profile (two warmups, five rounds, nine calls per round):

```bash
./build-numpy-compare/benchmark_linalg --suite reductions --full
python3 benchmarks/benchmark_numpy_reductions.py --profile full
```

Run the automated three-pair sequence (it alternates RCC-first and NumPy-first,
checks prerequisites, and saves separate logs under `/tmp`):

```bash
bash benchmarks/run_numpy_comparison.sh quick
bash benchmarks/run_numpy_comparison.sh full
```

The runner stops on the first failed command and prints the log directory. To
pin both programs to the same allowed logical CPU, optionally set
`RCC_BENCH_CPU` to that CPU number, for example `RCC_BENCH_CPU=2`. Do not pin
to a CPU that is unavailable in the current cpuset. The runner defaults to no
CPU affinity restriction.

## Reading results

Compare each matching dtype/operation row, not just suite wall time. Use the
median of the per-run medians and report the spread across runs as well as each
run's IQR. The printed `total_seconds` includes all cases and checksum work;
per-case `median_us` is the primary timing.

Checksums should agree within a documented floating-point tolerance, not
necessarily bit-for-bit: NumPy and RCC may use different reduction orders.
A checksum match is a useful guard against different inputs or omitted work,
but is not a proof of elementwise numerical equivalence. For stronger
correctness checks, compare each complete output against a saved reference
using dtype-appropriate absolute and relative tolerances before interpreting
performance.

Do not combine float32 and float64, contiguous and transposed layouts, or
different operations into a single headline speedup. Report NumPy and Python
versions and retain the complete logs. Benchmark results do not replace the
RCC Release, Debug, ASan, or UBSan correctness suites.
