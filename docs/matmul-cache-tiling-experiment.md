# Matmul cache-tiling experiment

This benchmark is an isolated experiment. It does not change the production
`rcc::matmul` implementation.

For each shape and dtype, it compares:
- the current production `rcc::matmul` path for contiguous 2D operands;
- a benchmark-only `i-k-j` implementation with configurable square tiles.

Both implementations receive the same prebuilt inputs. Input creation is outside
the timed interval; output allocation and computation are inside it. The two
implementations are run in alternating order. The benchmark reports medians,
checksums, and maximum absolute output difference. The tiled loop preserves
ascending reduction order for each output element.

## Build

```bash
cmake -S . -B build-tiling-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DRCC_BUILD_TESTS=OFF \
  -DRCC_BUILD_BENCHMARKS=ON
cmake --build build-tiling-bench --target benchmark_matmul_tiling -j2
```

## Run

Arguments are `M K N TILE WARMUPS ROUNDS`; each round contains three timed
samples per implementation. Both float32 and float64 are measured.

```bash
mkdir -p tiling-results
for shape in "48 64 40" "96 96 80" "160 160 128"; do
  set -- $shape
  for tile in 8 16 32 64; do
    ./build-tiling-bench/benchmark_matmul_tiling \
      "$1" "$2" "$3" "$tile" 2 5 \
      | tee "tiling-results/${1}x${2}x${3}-tile${tile}.txt"
  done
done
```

## Interpretation

A speedup above 1 means the experimental tiled kernel was faster than the
production path for that specific shape, dtype, and tile size. A single winning
case is not enough to change production code. Look for repeatable gains across
multiple shapes and both dtypes, with matching checksums and negligible
`max_abs_error`. Re-run the benchmark in a fresh process if results are noisy.

This experiment is single-threaded and does not compare against NumPy, BLAS, or
other libraries. It is intended to answer only whether cache tiling improves
RCC's current 2D contiguous matmul path.
