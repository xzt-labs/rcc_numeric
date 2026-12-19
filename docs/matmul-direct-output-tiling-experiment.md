# Direct-input output-tiling matmul experiment

This experiment tests logical decomposition of the output matrix without
copying or packing either input. It does not split the numeric representation
of operands.

For each output tile, the candidate:
1. Reads the original contiguous left and right matrices directly by pointer.
2. Accumulates the tile in a reusable local buffer while traversing the full K
   dimension in ascending order.
3. Writes each completed output element to the result once.

There are no copied input submatrices, temporary input tensors, or repeated
small `rcc::matmul` calls. The benchmark includes output allocation, tile
accumulator allocation, accumulation, and final output writes. The checksum
is computed outside the timed interval. Both float32 and float64 are tested.

The candidate is intended to isolate whether output-local accumulation and
direct operand access can help independently of operand packing. It is
single-threaded, uses contiguous 2D inputs, and does not change production
code. The public output tensor currently follows the normal RCC allocation
path; any initialization cost is included in the candidate measurement.

## Build

```bash
cmake -S . -B build-direct-tiling-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DRCC_BUILD_TESTS=OFF \
  -DRCC_BUILD_BENCHMARKS=ON
cmake --build build-direct-tiling-bench --target benchmark_matmul_direct_output_tiling -j2
```

## Run

Arguments: `M K N TILE WARMUPS ROUNDS`. Each round records three samples
per implementation and alternates execution order. Use at least five warmups
and fifteen rounds for the longer comparison:

```bash
mkdir -p direct-tiling-results
for shape in "48 64 40" "96 96 80" "160 160 128" "256 256 256" "384 256 384" "512 512 512"; do
  set -- $shape
  for tile in 4 8 16 32 64; do
    echo "===== ${1}x${2}x${3} tile=${tile} ====="
    ./build-direct-tiling-bench/benchmark_matmul_direct_output_tiling \
      "$1" "$2" "$3" "$tile" 5 15 \
      | tee "direct-tiling-results/${1}x${2}x${3}-t${tile}.jsonl"
  done
done
```

A speedup above 1 means the candidate was faster than production. Compare
repeated runs, both dtypes, and all sizes. The error metric
`max_abs_error_scaled` divides maximum absolute error by
`max(1, max_abs(reference))`, avoiding misleading relative-error spikes
when an individual reference output is near zero. Checksums and error metrics
must be considered alongside timing. Do not promote the candidate based on a
single small shape or a marginal one-run win.
