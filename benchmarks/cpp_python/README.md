# RCC C++ vs Python numerical libraries

This directory contains an initial differential CPU benchmark for **2D float32 matrix
multiplication**. It compares the RCC C++ implementation against NumPy, SciPy BLAS,
PyTorch CPU, JAX JIT CPU and Numba JIT when those packages are installed.

Python libraries are external reference implementations; RCC remains a C++-only
runtime. This benchmark does not create or imply a Python API for RCC.

## Fair-comparison rules

- Identical deterministic float32 input matrices are passed to every backend.
- RCC output and every library output are checked against NumPy with
  `rtol=2e-4`, `atol=2e-4`.
- Single-thread execution is enforced after imports with `threadpoolctl` and
  verified by recording the active thread pools in the JSON report.
- The requested repetition count is used for every matrix size; it is not silently
  reduced for larger matrices.
- Both C++ and Python use the nearest-rank p95 definition.
- JAX and Numba compilation is excluded from steady-state timings by a warmup call.
- The report records library versions, platform, timing statistics, GFLOP/s and
  numerical error.
- Missing optional libraries are reported; they are not silently substituted.
- These are CPU measurements. GPU backends are intentionally excluded.

The one-thread comparison is the first controlled baseline. A separate multi-thread
profile can be added later; mixing thread counts in this run would make the initial
comparison harder to interpret.

## Build and run (Ubuntu)

From the repository root:

```bash
python3 -m venv .venv-bench
. .venv-bench/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy numba threadpoolctl
# Install PyTorch and JAX only if desired; their packages are substantially larger.

g++ -O3 -march=native -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic \
  -I include benchmarks/cpp_python/rcc_matmul_runner.cpp \
  -o /tmp/rcc_matmul_runner

g++ -O3 -march=native -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic \
  -I include benchmarks/cpp_python/rcc_matmul_blocked_runner.cpp \
  -o /tmp/rcc_matmul_blocked_runner

python benchmarks/cpp_python/benchmark_matmul.py \
  --runner /tmp/rcc_matmul_runner \
  --sizes 32,64,128,192,256 \
  --repeats 7 \
  --output benchmarks/cpp_python/results/matmul-single-thread.json

python benchmarks/cpp_python/benchmark_matmul.py \
  --runner /tmp/rcc_matmul_blocked_runner \
  --sizes 32,64,128,192,256 \
  --repeats 21 \
  --output benchmarks/cpp_python/results/matmul-blocked-single-thread.json
```

If the compiler reports unresolved ICU symbols, use the repository's CMake build
configuration instead; the runner's direct dependencies may vary with the active
headers and build environment.

## Interpretation

- Compare median latency and GFLOP/s for performance.
- Check `correct` before interpreting any speed result.
- `max_rel_error_floor_1e-6` is a diagnostic, not a universal accuracy metric.
- NumPy and SciPy may use optimized native BLAS kernels even though their public API
  is Python. This is expected and is precisely why they are useful references.
- Numba and JAX JIT timings exclude first-call compilation; compilation cost is not
  included in steady-state kernel latency.
- The initial suite does not measure peak memory, energy, GPU execution or end-to-end
  model training/inference.
- Do not compare results from different machines as if they were controlled A/B runs.

## Current coverage

| Operation | RCC implementation | Python references |
|---|---|---|
| 2D contiguous float32 matmul | `rcc::matmul`, experimental tile-32 blocked runner | NumPy, SciPy `sgemm`, PyTorch, JAX, Numba |

The next operations should be added only after matching the exact RCC and reference
semantics: elementwise arithmetic, unary math, reductions/statistics, activations,
normalization and attention. Each benchmark must include a correctness check.
