# RCC Python-Reference Contract Contrast — A3

**Project:** RCC-PY2CPP-001  
**Repository:** `xzt-labs/rcc_numeric`  
**Branch:** `codex/rcc-ai-engine-core-migration-2026-12-17`  
**Base inspected:** `c48c56b3934bd0ea6105bda4e1abc6b8b6e19cde`  
**Method:** static comparison of RCC public C++ headers/tests against upstream Python-library contracts.  
**Execution boundary:** no local build, Python oracle, or numerical differential run was performed for this report.

## 1. Purpose and comparison rules

This is not a plan to reproduce all of Python, NumPy, PyTorch, SciPy or Hugging Face. It identifies the behavior RCC needs to implement in C++ for its declared AI-engine scope.

For each capability:
- retain existing RCC code when it provides the required behavior;
- extend it only for a selected model/training requirement;
- record intentional differences instead of assuming full framework parity;
- use Python implementations as development-time oracles/fixture generators only;
- do not add Python to the C++ runtime.

The comparison separates:
1. **API surface** — what operations exist.
2. **Behavioral contract** — shapes, dtypes, masks, state, errors and edge cases.
3. **Numerical contract** — accumulation, stability, precision and tolerances.
4. **Model compatibility** — exact architecture, tokenizer, weights and generation semantics.

Code presence is not proof of parity. No component is declared production-ready by this static contrast.

## 2. Reference sources

- NumPy 2.x array model: https://numpy.org/doc/stable/reference/arrays.html
- NumPy 2.x promotion: https://numpy.org/doc/stable/reference/arrays.promotion.html
- PyTorch autograd mechanics: https://docs.pytorch.org/docs/stable/notes/autograd.html
- PyTorch scaled dot-product attention: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- PyTorch Module/state_dict: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html
- PyTorch optimizer state: https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.state_dict.html
- Hugging Face tokenizer pipeline: https://huggingface.co/docs/tokenizers/main/en/guides/pipeline
- Hugging Face generation: https://huggingface.co/docs/transformers/main_classes/text_generation
- Hugging Face GGUF: https://huggingface.co/docs/transformers/main/quantization/gguf
- Safetensors metadata: https://huggingface.co/docs/safetensors/metadata_parsing

## 3. Contract comparison matrix

| Area | Python reference contract relevant to RCC | RCC implementation found | Contrast / required action |
|---|---|---|---|
| Tensor model | NumPy ndarray is a homogeneous N-dimensional array with dtype, shape, strides and views. | `Tensor<T>` stores typed data with shape, byte strides, offset and shared storage; view/reshape/transpose/slicing APIs exist. | **KEEP.** Core model is suitable for the current CPU path. RCC intentionally rejects negative strides and overlapping layouts; do not add them unless a selected kernel/model needs them. Differentially test supported view semantics. |
| Dtypes | NumPy and PyTorch expose broader dtype families; model formats commonly include F16/BF16 and quantized representations. | float32, float64, int32 and int64 only. | **EXTEND AFTER TARGET SELECTION.** Current dtypes are enough for tests/toy models, not many pretrained artifacts or memory-efficient LLM inference. Choose exact required types from the selected model file; avoid speculative dtype expansion. |
| Promotion | NumPy 2.x has defined array/array and weak Python-scalar promotion rules; mixed precision behavior is not equivalent to plain C++ common_type. | RCC defines tensor promotion and a weak-scalar rule for its four dtypes. | **KEEP + VALIDATE.** The current implementation is deliberately a subset, not complete NumPy promotion. Build oracle cases for every supported pair/scalar combination and document intentional differences. |
| Broadcasting/elementwise | NumPy/PyTorch align trailing dimensions and require equal dimensions or singleton expansion. | RCC implements broadcast shape/indexing and binary/scalar operations. | **KEEP + VALIDATE.** Test zero-sized dimensions, scalar/rank-0 behavior, mixed dtypes and error parity. Add only missing operators needed by selected model kernels. |
| Reductions/matmul | NumPy/PyTorch define axis, keepdim, dtype and accumulation semantics; matmul supports vector, matrix and batched cases. | RCC has reductions/statistics and vector/matrix/batched matmul with batch broadcasting. | **KEEP + VALIDATE.** Contrast axis normalization, empty reductions, accumulation dtype, NaN/Inf and precision. General decompositions are not an immediate decoder-only inference requirement. |
| Autograd | PyTorch records a dynamic reverse-mode graph, accumulates gradients and has grad/no-grad/inference modes. | RCC has reverse-mode nodes, backward traversal, accumulation, broadcasting gradients, shape transforms, arithmetic, reductions, matmul, activations, normalization, RoPE and attention gradients. | **KEEP + EXTEND.** Useful first implementation. Add finite-difference gradcheck for every supported backward path. A dedicated inference path already exists through tensor-only forward methods; formal graph-mode controls can be added only if training APIs need them. |
| Neural primitives | PyTorch provides activations, normalization, SDPA with optional mask/dropout/causal/scale/GQA parameters. | RCC has activations, softmax/log-softmax, LayerNorm, RMSNorm, RoPE and SDPA with causal flag and scale. | **KEEP + VALIDATE.** Current SDPA does not expose arbitrary attention masks, dropout or GQA. Add only the variant required by the first target architecture; compare forward outputs and Q/K/V gradients. |
| Modules | PyTorch Module manages named parameters, buffers, training/eval state and state_dict. | RCC has Linear, Embedding, LoRALinear, LayerNorm, MultiHeadAttention, TransformerBlock and DecoderModel; modules expose parameter vectors. | **KEEP + EXTEND.** RCC's custom decoder is not an interchangeable PyTorch architecture. It needs stable parameter names/metadata and explicit config-to-module mapping before external weights can be loaded. Add train/eval behavior only for modules whose behavior changes between modes. |
| Losses | PyTorch exposes broad loss APIs with shape/reduction/weighting contracts. | RCC has MSE, BCE-with-logits and multiclass cross entropy. | **KEEP + VALIDATE.** Sufficient initial subset for simple training. Validate reduction, target shape, ignore-index/weighting only if needed by selected training path. |
| Optimizers | PyTorch optimizers manage parameter groups, per-parameter state, hyperparameters and serializable state_dict. | RCC has SGD, Momentum, Adam, AdamW, StepLR, gradient clipping and in-memory state snapshots/load_state_dict. | **KEEP + VALIDATE.** Core algorithms exist. Parameter groups and persisted optimizer/scheduler state are not present in the model checkpoint path. Add persistence for resumable training only when required. |
| Dataset/batching | PyTorch Dataset/DataLoader separates sample access, batching, sampling, shuffling and worker execution. | RCC has generic typed TensorDataset and a second legacy double-only Dataset API. | **CORRECT / INTEGRATE.** A2 found duplicate APIs; generic typed TensorDataset is the likely canonical API. Resolve consumers and register the existing legacy test before removing or deprecating anything. |
| Training loop | PyTorch training composes model, loss, backward, optimizer, scheduler, data loader and checkpoint lifecycle. | RCC has train_step and tested training examples for Linear, decoder and LoRA. | **KEEP + EXTEND.** This is a training primitive/demo path, not a full trainer. Do not build a broad trainer before choosing dataset and checkpoint requirements. |
| KV cache / decode | Transformers generation reuses past key/value states and provides cache strategies, context and generation configuration. | RCC has fixed-capacity KVCache and DecoderModel incremental single-prompt generation. | **KEEP + EXTEND.** The current path has a fixed capacity derived from prompt + requested new tokens and no batch scheduler. Add model-specific context policy, EOS/stop conditions, robust capacity checks and batching as the selected target requires. |
| Sampling/generation | Transformers GenerationConfig includes token limits, EOS and stopping criteria plus multiple decoding strategies. | RCC supports greedy, temperature, top-k, top-p and repetition penalty. | **KEEP + EXTEND.** Current generation returns a fixed number of new tokens; no EOS/stop-string/streaming/beam-search interface was found. Implement only the required stop behavior and deterministic parity cases first. |
| Tokenizer | Tokenizers pipeline can include added-token handling, normalization, pre-tokenization, BPE/WordPiece/Unigram/WordLevel model, post-processing and decoding. | No tokenizer implementation or tokenizer artifact loader found under `include/rcc/`. | **IMPLEMENT.** This is a hard blocker for raw-text inference. Select tokenizer from the chosen model; reproduce its exact configuration and fixtures rather than writing a generic tokenizer by guesswork. |
| External model weights | PyTorch/Hugging Face load model state and map named tensors to a known architecture; GGUF includes metadata/tensors and quantized types; Safetensors describes dtype, shape and data offsets. | RCC checkpoint is a custom format for ordered float32/float64 parameters. No GGUF/Safetensors loader found. | **IMPLEMENT ONE FORMAT.** The internal checkpoint is not an external loader. Choose the format actually supplied by the first target model, parse safely, validate bounds/dtypes/shapes, and map tensor names explicitly. |
| Model configuration | Transformers configuration defines architecture dimensions, layer counts, attention variants, RoPE, token IDs and other model-specific behavior. | DecoderModel constructor accepts a small set of dimensions; no external config parser/architecture registry found. | **IMPLEMENT FOR ONE ARCHITECTURE.** Do not claim Llama/Qwen/DeepSeek compatibility based on a generic decoder. Reject unsupported config fields explicitly. |
| Precision/quantization | Model artifacts may use F16/BF16 or packed quantized blocks; kernels must interpret the exact storage and compute types. | No half/bfloat16 Tensor type or quantized storage/kernel path found. | **DEFER UNTIL TARGET.** Pick the model artifact and its exact quantization first. Preserve a clear distinction between storage dtype and compute/accumulation dtype. |
| Backend | PyTorch dispatches operations across supported devices/backends; high-performance attention and matmul may use specialized kernels. | Portable CPU implementation and a contiguous 2D matmul fast path; no GPU backend found. | **KEEP CPU FIRST.** Benchmark and profile before SIMD/threading. GPU is not required for the first validated CPU inference route. |

## 4. Important RCC-specific integration findings retained from A2

### A2-INT-001 — Duplicate dataset APIs
- `data.hpp` contains generic `TensorDataset<Feature, Target>`.
- `dataset.hpp` contains a separate double-only `Dataset`.
- The umbrella header includes the legacy `dataset.hpp`, not the generic `data.hpp`.
- `tests/test_dataset.cpp` exists but is not registered in the current CMake test list.

**Decision:** consolidate only after checking existing consumers; do not delete the legacy API prematurely.

### A2-INT-002 — Umbrella header coverage
The public umbrella header does not directly expose all intended public components, including generic data and checkpoint APIs.

**Decision:** define the public C++ surface and add a package-consumer compile test before claiming integration completeness.

### A2-SCOPE-001 — Superseded Python API roadmap
The earlier Python bindings/wheels roadmap is historical. The active contract is the C++ AI engine scope. Python is only a reference/oracle tool outside the runtime.

## 5. What the contrast says about the first real inference path

The shortest meaningful end-to-end path is:

1. Load the exact tokenizer configuration and encode prompt text to token IDs.
2. Parse the chosen model's config and weight artifact.
3. Validate and map each external tensor name, shape and dtype to the existing RCC model parameters.
4. Construct or adapt the required architecture using existing RCC modules.
5. Run prefill, then incremental decode using the existing KV cache.
6. Apply the required sampling and stop-token rules.
7. Decode token IDs back to text.
8. Compare tokenizer IDs, selected intermediate tensors, logits and output tokens with an independent reference implementation.

The first target must be one concrete model artifact. Its architecture, tokenizer, format, dtype/quantization, context length and special-token behavior determine what needs to be implemented. Do not build all tokenizer algorithms, all model formats or all Transformer variants up front.

## 6. Recommended order after A3

1. Close validation for the current RCC HEAD and resolve the A2 dataset/umbrella integration findings.
2. Select one real model artifact and record its exact config, tokenizer, file format, weight types and context rules.
3. Create reference fixtures from the model's trusted implementation: tokenizer IDs, parameter names/shapes, intermediate activations and logits.
4. Implement the minimum tokenizer + model loader + config/weight mapper for that artifact.
5. Extend only the RCC modules/dtypes/kernels that the selected model requires.
6. Run end-to-end CPU inference and compare against the reference.
7. Add training/fine-tuning support for that same architecture only after inference parity is established.

## 7. Validation boundary

This report is a source-level contract comparison, not a numerical parity report. It does not establish that RCC matches NumPy/PyTorch numerically, that the current local checkout passes, or that any external model can be loaded. Those claims require executable differential fixtures and local/CI results for the exact commit.

## 8. A3 conclusion

RCC already has reusable foundations for tensors, operations, autograd, neural primitives, modules, optimizers, training examples, KV caching and a small autoregressive decoder. The highest-value missing work for practical pretrained-model inference is the integration bridge: tokenizer, external weight loader, model configuration/parameter mapping, required precision, and reference-based end-to-end validation.

The correct next step is not to rewrite the mathematical core. It is to choose one real target model and implement the smallest verified C++ path from its files and prompt text to generated output.
