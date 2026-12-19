# Prepared iteration carries

The general IterationPlan validates operand layouts, effective broadcast strides,
maximum reachable offsets, and per-axis rewind distances before traversal.

For an axis with element stride s and extent d, the carry distance is:

`rewind = s * (d - 1)`

During traversal, a normal coordinate increment adds `s`; wrapping the
coordinate subtracts the prevalidated `rewind`. The old loop repeated checked
multiplication and checked offset arithmetic during iteration. The prepared
loop performs those checks once, before touching element data.

Scalar and rank-1 plans use dedicated paths: a scalar invokes the visitor once,
and a vector advances its operand offsets linearly without allocating a
coordinate odometer. Higher-rank plans retain the odometer because arbitrary
broadcast layouts require dimension carries.

The same precomputed rewind distances are reused by the general strided binary
kernel. Bounds and overflow are still validated before traversal. Negative
strides remain unsupported; this change does not broaden view semantics.

This is a structural optimization, not a performance claim. Validate it with
the full Release and ASan/UBSan suites, then measure contiguous, broadcast,
transposed, stepped, and offset views on the target CPU.