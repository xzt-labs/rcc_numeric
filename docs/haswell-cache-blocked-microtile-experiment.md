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

~~~sh
cmake -S . -B /tmp/rcc-haswell-blocked-build \
  -DCMAKE_BUILD_TYPE=Release -DRCC_BUILD_TESTS=OFF -DRCC_BUILD_BENCHMARKS=ON
cmake --build /tmp/rcc-haswell-blocked-build --target benchmark_matmul_haswell_blocked -j2
python3 -m py_compile benchmarks/benchmark_matmul_haswell_blocked.py
python3 benchmarks/benchmark_matmul_haswell_blocked.py \
  --binary /tmp/rcc-haswell-blocked-build/benchmark_matmul_haswell_blocked \
  --rounds 9
~~~

Start with the large cases only if runtime is constrained:

~~~sh
python3 benchmarks/benchmark_matmul_haswell_blocked.py \
  --binary /tmp/rcc-haswell-blocked-build/benchmark_matmul_haswell_blocked \
  --rounds 9 --only-large
~~~

## Haswell host results

Local run on the user's Haswell host, with OpenBLAS 0.3.34.237.2 configured
and verified at one thread. The host reported 32 KiB L1d, 256 KiB L2, and
3 MiB L3. The driver completed all 10 dtype/shape combinations and validated
all eight configurations against NumPy.

The table reports the fastest candidate configuration per case. Times are
medians in microseconds; the ratio is candidate time divided by NumPy time.

| dtype | shape (M,K,N) | fastest tile/block | candidate µs | NumPy µs | ratio |
|---|---:|---:|---:|---:|---:|
| f32 | 384×256×384 | 4×2 / 64×32 | 4856.678 | 1048.440 | 4.63× |
| f32 | 512×384×512 | 2×4 / 64×64 | 12388.046 | 4953.499 | 2.50× |
| f32 | 768×512×768 | 2×4 / 64×64 | 37934.441 | 8773.695 | 4.32× |
| f32 | 383×255×383 | 4×2 / 64×64 | 5490.947 | 1128.287 | 4.87× |
| f32 | 385×257×385 | 4×2 / 64×32 | 5371.885 | 1118.060 | 4.80× |
| f64 | 384×256×384 | 2×4 / 64×64 | 9719.435 | 2283.385 | 4.26× |
| f64 | 512×384×512 | 2×4 / 32×64 | 24403.350 | 7211.048 | 3.38× |
| f64 | 768×512×768 | 4×2 / 64×64 | 80178.781 | 17753.298 | 4.52× |
| f64 | 383×255×383 | 4×2 / 64×64 | 9823.690 | 2359.410 | 4.16× |
| f64 | 385×257×385 | 4×2 / 64×64 | 10005.371 | 4728.794 | 2.12× |

The f64 385×257×385 NumPy samples varied substantially (about 2.34–7.21
ms), so its 2.12x ratio is less stable than the other comparisons. Several
other NumPy runs also show occasional outliers; medians are reported rather
than selecting individual best samples.

## Interpretation and promotion gate

Correctness passed for every candidate, but no candidate approached NumPy:
the fastest blocked kernel was 2.50–4.87x slower for f32 and 2.12–4.52x
slower for f64 in these runs. The larger 2x4 and 4x2 register tiles generally
improved on the 2x2 baseline, while outer cache blocking alone did not produce
a consistent gain. No block/tile combination is a production candidate.

Because the measured implementation remains substantially slower than the
existing optimized BLAS baseline, a deeper assembly/spill investigation is
not justified as a promotion step for this implementation. The result does
not establish that cache blocking is intrinsically ineffective; it rejects
these specific microtiles, loop structure, and block sizes on this host.

Keep this experiment benchmark-only. Do not add production dispatch or an
automatic tile selector from these results.
