# Matmul multi-output microkernel experiment

This is an isolated benchmark. It does not change the production
`rcc::matmul` implementation.

The candidate computes a small group of adjacent output columns together.
For each output row and column group, it keeps one accumulator per lane,
loads each left-hand value once, and reuses it across the group of right-hand
values. Candidate widths are 1, 2, 4, 8, and 16.

Each output accumulates the reduction dimension in ascending order, matching
the production kernel's per-output reduction order. The experiment is limited
to float32 and float64; it does not replace or bypass the checked integer
matmul path. Both production and candidate include output allocation in the
timed interval. Inputs and checksums are outside that interval.

## Build

```bash
cmake -S . -B build-microkernel-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DRCC_BUILD_TESTS=OFF \
  -DRCC_BUILD_BENCHMARKS=ON
cmake --build build-microkernel-bench --target benchmark_matmul_microkernel -j2
```

## Run

Arguments: `M K N WARMUPS ROUNDS`. Each round records three samples per
implementation and alternates execution order.

```bash
mkdir -p microkernel-results
for shape in "48 64 40" "96 96 80" "160 160 128"; do
  set -- $shape
  ./build-microkernel-bench/benchmark_matmul_microkernel \
    "$1" "$2" "$3" 2 5 \
    | tee "microkernel-results/${1}x${2}x${3}.jsonl"
done
```

Each JSON line reports dtype, shape, width, production and candidate medians,
speedup, checksums, and maximum absolute output error. A speedup above 1 means
the candidate was faster for that exact case. Compare repeated runs and both
dtypes; do not promote a narrow win into production without stable gains and
correctness validation.

This is a single-threaded CPU experiment. It does not compare against NumPy,
BLAS, or other libraries, and it makes no claim about larger transformer
workloads. The production implementation remains unchanged.
