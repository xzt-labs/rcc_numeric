# RCC Autograd stage report

## Delivered

Header: `include/rcc/autograd.hpp`

- Floating-point `Variable<T>` values with optional gradient tracking.
- Reverse-mode graph nodes with parent links and backward callbacks.
- Topological traversal and reverse-order gradient propagation.
- Explicit seed gradients for non-scalar outputs.
- Gradient accumulation on leaves and `zero_grad()`.
- Broadcasting-aware backward reduction for binary elementwise operations.
- Gradients for add, subtract, multiply and divide.
- Gradients for full and single-axis sum/mean.
- Gradients for ReLU, sigmoid, tanh, GELU and SiLU.
- Gradients for softmax and log-softmax.
- Gradients for LayerNorm and RMSNorm, including scale and bias parameters.
- Scaled dot-product attention gradients for query, key and value, including batch broadcasting and causal masks.
- Gradients for vector, 2D and batched matrix multiplication, including accumulation across broadcast batch dimensions.
- Gradients for global and axis variance and standard deviation.
- LayerNorm, RMSNorm and attention input gradients are checked against central finite differences.

## Contracts and limits

- Autograd currently supports `float` and `double`; integer differentiation is rejected at compile time.
- Matmul backward covers vector, matrix and batched operands; more finite-difference coverage is still required.
- Variance and standard-deviation backward rules are implemented for global and axis reductions; zero-standard-deviation slices use a zero subgradient.
- The graph is retained after backward; intermediate gradients are reset per backward pass while leaf gradients accumulate until `zero_grad()`.
- This is an initial reverse-mode engine; it is not yet complete for every forward operation.

## Validation

The dedicated test suite checks:
- Chain rule and shared graph branches.
- Broadcasting gradient reduction.
- Elementwise derivatives and division.
- Full and axis reduction gradients.
- vector and batched matrix multiplication gradients;
- variance and standard-deviation gradients, including extreme finite values.
- Repeated backward accumulation and zeroing.
- Invalid seeds and variables without gradient tracking.

The suite is included in `tests/run_all.sh` and has an ASan/UBSan CI job. The exact latest CI result must be checked before this stage is called validated. No local execution on the user's machine has been performed.

## Next work

1. Expand central finite-difference checks across vector/batched matmul, variance/stddev, activation, loss, normalization and attention gradients.
2. Define graph-release and mutation/versioning behavior for long-running training workloads.
3. Add backward rules for any future differentiable kernels before exposing them as trainable operations.
