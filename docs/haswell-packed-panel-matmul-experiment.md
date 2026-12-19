# Haswell packed-panel matmul experiment

This benchmark-only experiment tests a simpler output-column SIMD strategy.
It does not modify the production matmul implementation.

## Design

The right operand is supplied as a transposed view backed by a row-major
[N,K] allocation. The kernel packs one N panel into a temporary [K,block_n]
buffer. Adjacent output columns are then contiguous.

For each output row and SIMD-width group of columns, the kernel broadcasts
one A value, loads the corresponding contiguous packed-B values, and updates
one vector accumulator across K. This avoids horizontal reductions over K
and reuses each packed B panel across all M output rows.

The only tuning parameter is block_n (16, 32, or 64). There is no separate
MR/NR selector, automatic dispatch, thread pool, or production integration.

## No hidden work

The timed C++ call includes:
- output allocation;
- packed-panel scratch allocation;
- every RHS panel copy/transposition;
- the complete multiply and output stores.

Input creation, warmup, process startup, output serialization, and numerical
validation are outside the timed region. These exclusions are identical for
the packed kernel, RCC baseline, and NumPy comparison. The packed kernel does
not reuse a prepacked operand between calls.

The Python driver verifies BLAS is limited to one thread, alternates candidate
order, records all samples, and reports medians. It validates every candidate
against NumPy before timing and checks small/empty boundary cases afterward.

## Promotion criteria

A candidate is not promoted based on one shape or a best-of-run sample.
It must:
1. pass all numerical and boundary checks;
2. beat the existing RCC matmul baseline on representative shapes;
3. show a repeatable improvement across both dtypes and regular/irregular
   dimensions;
4. retain the full end-to-end packing and allocation cost in the comparison;
5. remain simple enough to maintain without architecture-specific dispatch
   complexity.

NumPy/OpenBLAS is reported as an external optimized reference, not as a
requirement that a small portable library immediately match a vendor BLAS.

## Run

~~~sh
cmake -S . -B /tmp/rcc-haswell-packed-build \
  -DCMAKE_BUILD_TYPE=Release -DRCC_BUILD_TESTS=OFF -DRCC_BUILD_BENCHMARKS=ON
cmake --build /tmp/rcc-haswell-packed-build --target benchmark_matmul_haswell_packed -j2
python3 -m py_compile benchmarks/benchmark_matmul_haswell_packed.py
python3 benchmarks/benchmark_matmul_haswell_packed.py \
  --binary /tmp/rcc-haswell-packed-build/benchmark_matmul_haswell_packed \
  --rounds 9
~~~

## Results

Pending execution on the Haswell host. Do not promote the implementation
until the local end-to-end measurements satisfy the criteria above.
