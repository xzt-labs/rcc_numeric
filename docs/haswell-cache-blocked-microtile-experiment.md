# Haswell blocked matmul microtile experiment

This is an isolated benchmark experiment. It does not modify the production
matmul implementation or the existing 2x2 candidate.

## Questions

1. Does a larger register microtile reuse input vectors more effectively?
2. Does grouping output tiles into M/N cache blocks improve locality?
3. Does the larger live accumulator set create spills that erase the reuse gain?

## Candidates

The benchmark uses the transposed RHS backing layout already used in the
previous experiments. Both operands are read directly; there is no explicit
packing, scratch heap allocation, or worker-thread pool.

Register microtiles:
- 2x2: four independent vector accumulators.
- 2x4: eight accumulators; each A vector can feed four output columns.
- 4x2: eight accumulators; each B vector can feed four output rows.

M/N blocking:
- no outer blocking (one whole-matrix block);
- 16x16 and 32x32 for the 2x2 microtile;
- 64x64 for 2x2;
- 32x64 and 64x64 for 2x4;
- 64x32 and 64x64 for 4x2.

The rough input-panel footprint for one M/N block is
(BM*K + BN*K) * sizeof(dtype). This is a working-set estimate, not a claim
that both panels remain resident in a particular cache. The best block size
depends on K, dtype, cache hierarchy, associativity, and the generated code.

## Measurement protocol

The C++ timer includes allocation of a fresh output and the complete blocked
kernel. Input generation, warmup, serialization, process startup, and numerical
validation are outside the timed region. The Python driver:
- enforces and verifies one BLAS thread with threadpoolctl;
- alternates candidate order between rounds;
- uses at least five rounds (nine by default);
- compares every candidate against NumPy with dtype-specific tolerances;
- reports all samples, medians, and candidate/NumPy ratios.

NumPy timings use the same prebuilt input values and include output allocation.
They are measured separately in the same Python process. They are not a claim
of parity in call overhead with the C++ harness.

## Run on the Haswell host

```sh
cmake -S . -B /tmp/rcc-haswell-blocked-build \\
  -DCMAKE_BUILD_TYPE=Release -DRCC_BUILD_TESTS=OFF -DRCC_BUILD_BENCHMARKS=ON
cmake --build /tmp/rcc-haswell-blocked-build --target benchmark_matmul_haswell_blocked -j2
python3 -m py_compile benchmarks/benchmark_matmul_haswell_blocked.py
python3 benchmarks/benchmark_matmul_haswell_blocked.py \\
  --binary /tmp/rcc-haswell-blocked-build/benchmark_matmul_haswell_blocked \\
  --rounds 9
```

Start with the large cases only if runtime is constrained:

```sh
python3 benchmarks/benchmark_matmul_haswell_blocked.py \\
  --binary /tmp/rcc-haswell-blocked-build/benchmark_matmul_haswell_blocked \\
  --rounds 9 --only-large
```

## Interpretation and promotion gate

A faster result is not sufficient by itself. Inspect the generated assembly for
2x4 and 4x2, especially the K loop. Check whether accumulator vectors are
spilled/reloaded, and distinguish those spills from ordinary stack-frame,
pointer, and loop-counter traffic. Record CPU/cache information alongside the
results. Keep all candidates experimental unless gains are repeatable across
both dtypes and regular/irregular dimensions, correctness passes, and the
improvement survives a fair comparison with the existing 2x2 candidate.

No production dispatch or automatic tile selector is introduced here.
