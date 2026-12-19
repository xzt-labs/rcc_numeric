# Fair RCC rows8_register vs NumPy matmul benchmark

This is a benchmark-only comparison. It does not change the production matmul
implementation.

## Compared operation

- RCC: the existing `row_blocked_register_transposed` implementation in
  `benchmark_matmul_strategy_selector.cpp`.
- NumPy: `A @ B`, using the NumPy build's BLAS backend with one BLAS thread.

For each case, both implementations receive logically identical values:
`A` is an M x K C-contiguous matrix; `B` is the transpose view of an
N x K C-contiguous backing matrix, so its logical shape is K x N and its
strides are (itemsize, K * itemsize). Neither side explicitly copies or packs
B before the timed operation.

Inputs are generated once per case outside timed regions. The deterministic
integer-to-float construction matches the C++ benchmark: values are
`(((index * 37 + seed * 19) % 101) - 50) / 101`, with seeds 11 and 17.
The float32 and float64 paths retain their respective dtypes; no dtype
conversion is timed.

## Timed and untimed work

Timed on both sides:
- matrix multiplication;
- allocation of a fresh M x N output.

Outside timing on both sides:
- input generation and layout/view construction;
- warmup;
- output serialization;
- numerical comparison and error calculation;
- process startup for the RCC harness.

NumPy may perform internal BLAS packing or other implementation-specific
preparation. That work is not disabled or hidden: it is part of the NumPy
matmul call and therefore included in its measured time. RCC is measured
through the actual rows8_register function, not a Python reimplementation.

The Python driver launches the RCC harness for each RCC sample. Process
startup is outside the C++ timer. NumPy's Python operator/API dispatch remains
inside the NumPy timed call; this small fixed overhead is expected to be
negligible for the large matrices in this first suite, but this harness must
not be reused to draw conclusions about tiny matrices. A future small-matrix
comparison would need a same-process native-call harness. The driver alternates
RCC-first and NumPy-first sample order to reduce systematic ordering bias. The NumPy output is deleted
after each timed sample so an earlier output does not remain live during the
next operation. RCC output serialization occurs after the C++ timer.

## Threading and reporting

The driver sets common BLAS thread environment variables to one before
importing NumPy, then uses threadpoolctl to enforce and verify one BLAS thread.
It fails rather than silently proceeding if no BLAS pool is detected or the
thread limit cannot be enforced. This first comparison is single-threaded;
NumPy multithreaded results, if collected later, must be reported separately.

The default suite runs nine measured samples for each of four large shapes and
both float32 and float64. It reports medians, individual samples, BLAS runtime
details, and maximum absolute/relative numerical error. NumPy's different
floating-point accumulation order means cross-library bitwise equality is not
required; explicit dtype-specific tolerances are checked.

## Build and run

Build the existing benchmark target with benchmarks enabled, then run:

```sh
cmake -S . -B /tmp/rcc-matmul-selector-build -DCMAKE_BUILD_TYPE=Release -DRCC_BUILD_BENCHMARKS=ON
cmake --build /tmp/rcc-matmul-selector-build --target benchmark_matmul_strategy_selector -j2
python3 -m pip install --user numpy threadpoolctl
python3 benchmarks/benchmark_matmul_numpy.py \
  --rcc-binary /tmp/rcc-matmul-selector-build/benchmark_matmul_strategy_selector \
  --rounds 9
```

The harness writes temporary RCC output files under
`/tmp/rcc-numpy-matmul-results` by default and removes them after validation.
It does not run or benchmark the production RCC matmul path.
