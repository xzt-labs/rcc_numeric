# Simulated matmul strategy selector

This is an isolated research prototype. It does not alter the production
matmul path.

## Hypothesis

For a transposed RHS view whose logical address is
`B(p,j) = storage[j*K + p]`, the current row-at-a-time kernel reloads the
same RHS values for each output row. A row-blocked candidate computes a small
fixed number of output rows together, loading each RHS scalar once per row
tile and reusing it across those rows.

The prototype compares:
- production `rcc::matmul`;
- a direct transposed-RHS reference;
- row tiles of 2, 4, and 6 output rows;
- `rows8_split_tail`: eight-row full tiles using `std::array<T, 8>` accumulators, followed by a separate scalar tail;
- `rows8_register`: eight-row full tiles using eight named scalar accumulators and advancing pointers, followed by a separate scalar tail;
- a selector-driven choice among those candidates.

Each candidate writes the same output shape, uses uninitialized output storage
only because every output is overwritten, allocates no packing buffer, starts
no threads, and preserves ascending reduction-index accumulation per output.
The two eight-row candidates preserve the same multiply-then-add sequence for each output; no FMA, reassociation, fast-math, or split reduction is introduced. Both use a separate scalar tail for remaining rows. `rows8_split_tail` uses a fixed-size accumulator array in full tiles; `rows8_register` uses eight named scalar accumulators and advancing pointers.

## First model (simulation only)

`matmul_strategy_model.hpp` estimates source-level scalar load work. It
compares the unchanged A-load/arithmetic work, RHS loads reduced by the row
tile, and a simple register-pressure penalty. It is a screening model, not a
cycle-accurate model and not a claim about DRAM traffic. Its coefficients are
not hardware-calibrated yet.

The selector is pure, `noexcept`, stateless, and fixed-size:
- no heap allocation;
- no I/O, timer, hardware query, calibration, or background task;
- no dynamic candidate container;
- no call from inside a multiply-accumulate loop.

The model is deliberately kept in `benchmarks/`; it is not wired into the
production API. This prevents an unvalidated heuristic from slowing existing
matmul calls.

## Measurement and overhead audit

Build with `RCC_BUILD_BENCHMARKS=ON`, then run:

```sh
./build-bench/benchmark_matmul_strategy_selector
```

Before timing, the benchmark runs 18 numerical edge fixtures per dtype:
six irregular/small shapes crossed with subnormal/near-zero, large-magnitude,
and non-finite input patterns. It also times four additional irregular shapes
that were not part of the original candidate set, to reduce shape-selection bias. The comparator treats paired NaNs as matching,
requires infinities to have the same sign, distinguishes positive and negative
zero, and requires exact equality for finite values. A mismatch aborts the run.
This avoids the common false pass where `std::max` silently ignores a NaN
difference.

The benchmark uses two warmups and nine interleaved timing phases with seven
repetitions per phase. It reports the unified rows8 candidate timing and exact
maximum error alongside the existing candidates. Selector nanoseconds per
call are reported separately from end-to-end operation timings. The selected end-to-end path recomputes the
selector once per matmul, so that decision cost is included in its timing. End-to-end timings include output allocation for
both production and candidates. Candidate kernels use only fixed-size local accumulators; no auxiliary heap
buffer or matrix packing is used.

A model win is not sufficient for promotion. The selected candidate must:
1. beat production repeatedly on the target CPU;
2. retain exact or explicitly accepted numerical agreement;
3. win across relevant sizes and both float32/float64, or be guarded by a
   reliable shape/dtype condition;
4. show that selection overhead is negligible relative to the operation;
5. introduce no allocation, thread, memory-copy, or hidden preprocessing cost.

## Focused large-shape validation

The benchmark accepts `--large-only` to avoid running the full candidate sweep
when checking larger matrices. This mode compares only production,
`rows8_split_tail`, and `rows8_register`, for both float32 and float64, at:

| M × K × N | Purpose |
|---|---|
| 384 × 256 × 384 | first larger step |
| 512 × 384 × 512 | medium-large |
| 768 × 512 × 768 | large |
| 1024 × 768 × 1024 | largest planned local run |

Each strategy gets one warmup and three measured samples; execution order is
rotated between rounds. Reported values are medians. Timing includes output
allocation, and both candidates must match production exactly under the
IEEE-aware comparator or the benchmark aborts. The ratio
`register_over_split_tail` below 1 means the register candidate is faster.
The mode does not run the selector or the broad set of row-block candidates.

Run it with:

```sh
./build-bench/benchmark_matmul_strategy_selector --large-only
```

Run the cases sequentially on the target machine. The 1024 × 768 × 1024 case
is intentionally last because it has the highest CPU cost. This is a focused
comparison, not evidence that one strategy wins for every shape or processor.

## Known limitations

- The load model ignores cache residency, prefetching, instruction scheduling,
  vectorization, register spills, and frequency variation.
- The benchmark currently targets 2D transposed RHS views, not batched,
  broadcast, integer, or arbitrary-stride inputs.
- The quick candidate set is not proof of a global optimum.
- The current selector is intentionally conservative only on equal model
  scores; it may still choose a candidate that loses on a real CPU. The
  benchmark results must be used to refine or reject the model.

The production kernel must remain unchanged until the target-hardware evidence
supports integration.
