# RCC linear algebra stage report

## Scope delivered in this stage

This stage adds a first portable CPU implementation of core reductions and 2D matrix multiplication.

### Public API

Header: `rcc/linalg.hpp`

- `sum(tensor)`: full reduction to a rank-0 tensor.
- `sum(tensor, axis)`: reduction over one axis; negative axes are supported.
- `mean(tensor)`: full mean; integer inputs accumulate and return float64.
- `mean(tensor, axis)`: axis mean; negative axes are supported.
- `variance(tensor)` and `variance(tensor, axis)`: population variance (ddof=0), using per-slice scaling followed by Welford accumulation to avoid intermediate overflow for finite values.
- `stddev(tensor)` and `stddev(tensor, axis)`: population standard deviation, computed directly from scaled variance to avoid unnecessary variance overflow.
- `min(tensor)` and `max(tensor)`: full and single-axis reductions.
- `matmul(left, right)`: vector dot product, vector/matrix and matrix/vector products, 2D matrix multiplication, and batched matrix multiplication with broadcasting over leading batch dimensions.

The matrix multiplication implementation accepts arbitrary readable tensor layouts, including non-contiguous views, and returns a new contiguous result. Leading batch dimensions follow the existing broadcasting rules. It is a portable reference implementation, not yet an optimized kernel.

## Neural network primitives added

Header: `rcc/nn.hpp`

- Activations: `relu`, numerically stable `sigmoid`, `tanh`, exact-erf `gelu`, and `silu`.
- Scaled `softmax` and `log_softmax` along a selected axis, with explicit NaN, positive-infinity and all-negative-infinity behavior.
- `layer_norm` and `rms_norm` over the final feature dimension, with magnitude scaling for large and tiny finite values; LayerNorm supports learned scale and bias.
- Scaled dot-product attention with batch broadcasting, optional causal masking and the documented exceptional-score policy.
- Rotary positional embeddings (RoPE) over even-sized final feature dimensions.
- The dedicated `tests/test_nn.cpp` suite is part of the complete test runner and has an ASan/UBSan CI job.

## Explicit limitations

- `matmul` supports vectors, matrices and batched matrices. Scalar operands are rejected.
- `min` and `max` support full and single-axis reductions; keepdims and multi-axis reductions are not included.
- No SIMD, threading, BLAS backend or GPU backend is included.
- Autograd backward rules now cover vector/batched matmul, variance/stddev, normalization and attention; additional finite-difference validation remains pending.
- Integer reduction promotes to double. Integer matrix multiplication follows the existing binary promotion rules and does not promise overflow-safe arbitrary-precision accumulation.

## Tests added

`tests/test_linalg.cpp` covers:
- Full and axis reductions for sum, mean, min, max, variance and standard deviation.
- Negative axes and extreme negative-axis rejection.
- Float and integer reduction dtypes.
- Scalar and empty tensor behavior.
- Empty reduction axes.
- Non-contiguous transpose views.
- Vector dot products, vector/matrix promotion, 2D and batched matrix multiplication, batch broadcasting, non-contiguous operands and zero inner dimensions.
- Activation functions, softmax/log-softmax, LayerNorm/RMSNorm, scaled dot-product attention, causal masking, RoPE, large-logit stability and non-contiguous inputs.
- Incompatible ranks and dimensions.

The suite is included in `tests/run_all.sh`. GitHub Actions is configured to run the complete 17-suite set under ASan/UBSan and an additional Clang build; current jobs have not yielded usable step logs.

## Validation status

GitHub Actions run #66 (run ID `50140566789`), for branch head `7edb3bf0112e9ee8fe17ae1d90264652a5bd2dea`, completed successfully:
- Full test runner: success (eight suites).
- Tensor ASan/UBSan: success.
- Axis ASan/UBSan: success.
- Linear algebra ASan/UBSan: success.
- Neural network primitives ASan/UBSan: success.

The first sanitizer run exposed invalid iterator arithmetic when a negative reduction axis was normalized but the original negative value was used for vector erasure. The implementation was corrected to erase using the normalized axis. The regression suite now includes the most-negative `ptrdiff_t` axis case; the subsequent full suite and sanitizers passed.

This is remote CI evidence only. No local execution on the user's machine has been performed.

## Next work

1. Add more independent reference and property-based tests for all reductions and matmul shapes.
2. Extend min/max to keepdims and multi-axis reductions if required by the model layer.
3. Expand finite-difference coverage for all autograd kernels.
4. Optimize CPU kernels only after correctness contracts and cold tests are stable.


## CPU performance work

A contiguous 2D `matmul` fast path uses raw contiguous pointers and an i-p-j accumulation order. General batched and non-contiguous cases retain the stride-aware reference path.

A standalone benchmark is available:
`sh benchmarks/run_matmul.sh`

It measures 64, 128, 256 and 384 square float32 matrices and reports average time and GFLOP/s. The benchmark has not been executed on the user's local hardware; no performance claim is made yet.
