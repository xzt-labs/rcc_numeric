# Stride-aware batched matrix multiplication

The portable batched `matmul` path prepares batch offsets once with
`IterationPlan<2>`. Matrix coordinates then use the affine address equations:

- `A(i,p) = A_batch + i * stride_A_row + p * stride_A_k`
- `B(p,j) = B_batch + p * stride_B_k + j * stride_B_column`

Strides are converted from bytes to elements once before entering the
multiply-accumulate loops. The inner loop is selected from the RHS column
stride: unit-stride columns use `i-p-j` to reuse each left value and stream
contiguous RHS/output rows; non-unit columns use a local output accumulator
with `i-j-p` traversal. Both paths accumulate `p` in ascending order.

The general path no longer creates batch/index vectors for every output
element and no longer calls checked `Tensor::at()` inside the inner product.
The `IterationPlan` validates batch offsets; Tensor layout validation already
covers the complete matrix-view bounds. A transposed RHS is read through its
strides rather than copied into a temporary contiguous tensor.

Integer multiply/add overflow checks remain active. Floating-point operation
order for each output remains ascending in the reduction dimension. Zero-sized
outputs and zero-length inner dimensions return the initialized all-zero
result without dereferencing input storage.

This is a structural optimization only. Release, ASan/UBSan, transposed-view,
broadcast-batch, integer-overflow, and target-hardware benchmarks are required
before making a speedup claim.
## Output initialization

When the reduction dimension `K` is nonzero, each output element is fully
written by the selected kernel. The result therefore uses internal
uninitialized storage and avoids a separate zero-fill pass. The first product
is still combined with positive zero, preserving the previous IEEE signed-zero
behavior; subsequent products use checked accumulation. When `K == 0`, the
result remains explicitly zero-initialized, as required by the empty-sum
identity. Empty output shapes return without reading either input.
