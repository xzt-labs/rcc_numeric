# RCC C++ AI Capability Inventory

**Repository:** `xzt-labs/rcc_numeric`  
**Branch inspected:** `codex/rcc-ai-engine-core-migration-2026-12-17`  
**Inspected HEAD:** `f36246f9c4d00a17b14c483b9e4cda2859e7c68b`  
**Purpose:** inventory existing C++ capabilities relevant to AI computation, training and inference.

## Scope decision

The target of this work is a C++ AI engine. Python libraries and projects (NumPy, PyTorch, SciPy, Transformers, tokenizers and model-format implementations) are behavioral and algorithmic references. Python is not a required runtime layer and a Python package/bindings API is not part of this target unless explicitly added later.

Do not recreate components that RCC already has. For each capability, preserve and validate working code, repair incomplete behavior, extend it where required, and replace/remove only when evidence justifies doing so.

## Repository structure

- `include/rcc/`: public header-only C++17 implementation.
- `src/`: currently a minimal translation unit.
- `tests/`: unit, boundary, integration, generated-property and sanitizer test programs/scripts.
- `benchmarks/`: CPU matrix multiplication microbenchmark.
- `docs/`: contracts, audits, stage reports, scope and roadmap.
- `.github/workflows/`: CI workflows.
- `CMakeLists.txt`: interface library target `rcc::numeric`, tests, optional sanitizers and benchmark, install/export package.

## Existing C++ capability inventory

| Area | Existing implementation | Current assessment |
|---|---|---|
| Tensor/storage | `tensor.hpp`: Tensor, shared vector storage, shape/strides/offset, dtype identification, checked sizes/offsets, astype, contiguity, clone, data pointers, element access, fill and views | Substantial base exists. Core audit and latest generated-view tests still need current-HEAD local validation. |
| Tensor transforms | reshape/view, flatten/ravel, transpose/permute, swapaxes/moveaxis, squeeze/expand_dims, slicing | Implemented subset. Advanced indexing, masks, negative strides and overlapping broadcast views are outside the current contract. |
| Dtypes | float32, float64, int32, int64; checked casts and promotion rules | Four dtypes only. float16/bfloat16 and quantized types are absent. Promotion and conversion coverage remains incomplete. |
| Elementwise ops | `operations.hpp`: tensor/tensor and tensor/scalar arithmetic, broadcasting, promotion, checked integer add/subtract/multiply, unary operations including sqrt/exp/log | Useful base, but the remaining checklist identifies operation-family gaps and differential coverage still needed. |
| Reductions/linear algebra | `linalg.hpp`: sum, mean, variance, stddev, min/max, vector/matrix/batched matmul with batch broadcasting | Initial portable CPU implementation. No general BLAS/LAPACK decomposition suite; optimized CPU kernels remain limited. |
| Neural math | `nn.hpp`: ReLU, sigmoid, tanh, GELU, SiLU, softmax/log-softmax, LayerNorm, RMSNorm, scaled dot-product attention, causal mask and RoPE | Relevant Transformer primitives exist. Broader reference comparisons and gradient checks remain necessary. |
| Autograd | `autograd.hpp`: floating-point Variable, reverse-mode graph, gradient accumulation, backward for multiple arithmetic, reduction, activation, normalization, attention and matmul paths | Initial reverse-mode implementation, not complete coverage of all forward operations. Graph lifetime/mutation contracts and gradcheck coverage remain open. |
| Modules/architectures | `modules.hpp`: Linear, Embedding, LoRALinear, MultiHeadAttention, TransformerBlock, DecoderModel | A small decoder architecture exists. It is not evidence of compatibility with a production pretrained architecture/model. |
| Losses | `losses.hpp`: MSE, BCE with logits, multiclass cross entropy | Initial training losses exist. Validate all shapes, numerical limits and gradients. |
| Optimizers | `optim.hpp`: SGD, Momentum, Adam, AdamW, StepLR, gradient clipping, optimizer state snapshots | Initial CPU implementations. Exact persisted training resume is not yet available. |
| Data | `data.hpp`, `dataset.hpp`: typed TensorDataset and sequential/reproducibly shuffled index batches | Basic in-memory batching only; no full file-backed/asynchronous DataLoader. |
| Runtime/KV cache | `runtime.hpp`: fixed-capacity KV cache; decoder incremental generation | Single-prompt CPU prototype. Context management, batching, paging and multi-request scheduling are absent. |
| Sampling | `sampling.hpp`: greedy and stochastic temperature/top-k/top-p/repetition-penalty sampling | Initial generation sampling. Needs parity fixtures and edge-case validation. |
| Checkpoints/serialization | `checkpoint.hpp`: versioned little-endian float32/float64 model-parameter checkpoint; `serialization.hpp`: tensor serialization | Model parameter persistence exists. Full optimizer/scheduler/RNG/trainer resume and external format compatibility are absent. |
| Backend/performance | Portable CPU path and contiguous 2D matmul fast path; benchmark target | No GPU backend, SIMD dispatch or parallel CPU execution. No performance claims without local benchmarks. |
| Packaging | CMake install/export target | C++ package exists. No Python bindings are required by the clarified C++-only target. |

## Reference-library mapping

| Python reference | Capabilities relevant to this C++ target | RCC starting point |
|---|---|---|
| NumPy | ndarray semantics, dtype, broadcasting, reductions, linalg, random | Tensor, operations, linalg; random coverage requires a separate audit. |
| PyTorch | autograd, modules, losses, optimizers, datasets, checkpointing | autograd, nn, modules, losses, optim, data, checkpoint. |
| SciPy / BLAS / LAPACK | stable numerical algorithms and matrix decompositions | linalg; decompositions and independent numerical references are gaps. |
| Hugging Face Transformers | model configurations, architecture behavior, generation semantics | TransformerBlock, DecoderModel, sampling; external architecture mapping is absent. |
| Tokenizers (e.g. Hugging Face Tokenizers / tiktoken) | tokenizer algorithms and exact vocabulary/merge behavior | No tokenizer implementation currently identified. |
| GGUF / Safetensors implementations | binary format contracts, metadata and tensor layout | No external model-weight loader currently identified. |

## Critical gaps before useful external-model inference

1. Tokenizer implementation and tokenizer fixtures.
2. At least one external model-weight format loader (chosen by target model; validate against real files).
3. Model configuration parsing and explicit architecture-to-RCC parameter mapping.
4. Dtype support appropriate to selected model weights, including a deliberate decision on fp16/bfloat16 and quantized formats.
5. Exact reference comparisons for logits and token generation using a real supported model.
6. Context-window policy, cache capacity handling and robust generation API.
7. Full integration tests from model files and prompt text through tokenization, prefill, decode and output.
8. CPU performance/memory measurements on target hardware; GPU is a later backend, not a prerequisite for the first CPU inference path.

## Validation status and evidence boundary

The repository contains dedicated test suites, generated view-property tests, GCC/Clang and ASan/UBSan scripts, CI workflows, and reports. Prior user-reported successful test results apply to earlier commits. The inspected HEAD is `f36246f`; its newly expanded generated view suite has not yet been confirmed by local execution in this inspection. Therefore this inventory distinguishes code presence from validated compatibility.

No local build or test was run as part of this remote repository inspection.

## A1 outcome

The project is not starting from zero. RCC already contains a broad first C++ foundation for tensors, numerical operations, autograd, neural primitives, training and a small autoregressive decoder runtime. The largest blockers for practical inference of external pretrained models are tokenizer, model-format loading, architecture/weight mapping, precision support and end-to-end comparison against a real reference model.

Next work should prioritize closing validation of the current code and then select one concrete target model/format. Implement only the missing path needed to load and run that model, reusing existing modules and runtime.
