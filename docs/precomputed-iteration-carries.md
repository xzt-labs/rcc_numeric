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
Before traversal, the plan also removes singleton dimensions and coalesces
adjacent axes when every operand satisfies the affine-contiguity condition
`outer_stride == inner_stride * inner_extent` (or both strides are zero for
a broadcast operand). The merged axis uses the inner stride and the sum of
the two prevalidated rewind distances. This preserves the exact row-major
logical visit order while reducing coordinate state and carry work. For
example, two contiguous operands with shape `(2, 3, 4)` need one traversal
axis instead of three; when one operand broadcasts across the first axis,
the inner `(3, 4)` axes can still be collapsed safely.
