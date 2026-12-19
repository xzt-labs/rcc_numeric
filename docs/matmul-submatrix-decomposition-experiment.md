# Matmul submatrix-decomposition experiment

This benchmark tests dividing a large matrix multiplication into smaller
matrix multiplications and combining their partial outputs. It is inspired by
decomposing a wide operation into smaller pieces, but it is not integer
arithmetic decomposition.

For each output block, the candidate:
1. Copies matching left and right input submatrices into compact buffers.
2. Calls the existing production `rcc::matmul` on those smaller tensors.
3. Adds the partial product into the corresponding output block.

Packing, allocation, small matmul calls, and accumulation are all included in
the candidate's timed interval. The benchmark therefore measures the complete
strategy rather than only its inner multiplication loop.

K blocks are accumulated in ascending order. Since each block matmul starts
its own partial sum, floating-point grouping differs from the full production
loop; exact equality is not expected. Maximum absolute and relative errors
are reported for float32 and float64. Integer matmul is excluded.

## Build

```bash
cmake -S . -B build-submatrix-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DRCC_BUILD_TESTS=OFF \
  -DRCC_BUILD_BENCHMARKS=ON
cmake --build build-submatrix-bench --target benchmark_matmul_submatrix_decomposition -j2
```

## Run

Arguments: `M K N BLOCK WARMUPS ROUNDS`. Each round records three samples
per implementation and alternates execution order.

Start with moderate sizes and block widths:

```bash
mkdir -p submatrix-results
for shape in "48 64 40" "96 96 80" "160 160 128" "256 256 256" "384 256 384"; do
  set -- $shape
  for block in 16 32 64; do
    echo "===== ${1}x${2}x${3} block=${block} ====="
    ./build-submatrix-bench/benchmark_matmul_submatrix_decomposition \
      "$1" "$2" "$3" "$block" 2 5 \
      | tee "submatrix-results/${1}x${2}x${3}-b${block}.jsonl"
  done
done
```

A speedup above 1 means the decomposed strategy was faster. Compare repeated
runs and both dtypes. Do not promote the strategy based on one small shape;
it must show repeatable gains on larger matrices without unacceptable
numerical error. This is a single-threaded CPU experiment and does not change
the production kernel.
