# RCC C++ AI Capability Assessment — A2

**Project:** RCC-PY2CPP-001  
**Repository:** `xzt-labs/rcc_numeric`  
**Branch:** `codex/rcc-ai-engine-core-migration-2026-12-17`  
**Inspected base:** `eb6c7cd1d73f4bcbb450e29c45698cec5d512197`  
**Assessment type:** static source, public-header, test-registration, documentation and CI review. No local execution was performed.

## 1. Scope clarification

The actual target is a C++ AI engine. Python libraries are references for behavior, algorithms, formats and differential fixtures only. A Python API, bindings and wheels are not requirements for this project and must not drive implementation priorities.

The previous `docs/python-ai-parity-roadmap.md` describes an earlier Python-API objective. It is retained as historical planning material, not the active implementation contract. The active scope is `docs/ai-engine-scope.md`.

## 2. Classification key

- **KEEP:** existing implementation is relevant and should be reused.
- **KEEP + VALIDATE:** useful implementation exists, but required behavioral/edge-case validation remains.
- **CORRECT / INTEGRATE:** code exists but public integration, duplicate APIs or contracts need correction.
- **EXTEND:** useful base exists but lacks capabilities required for the intended AI path.
- **IMPLEMENT:** no implementation was found for a required capability.
- **DEFER:** useful only after a concrete model/backend requirement justifies it.

These labels assess code presence and scope, not production readiness.

## 3. Component-by-component assessment

| Component | Existing code | Classification | Assessment / next action |
|---|---|---|---|
| Tensor/storage | `tensor.hpp` | KEEP + VALIDATE | Reuse Tensor, shared storage, views, strides, casts and memory checks. Finish latest generated-property validation and broader differential tests before changing the storage model. |
| Shape/views | `tensor.hpp` | KEEP + VALIDATE | Reshape/view, slicing, transpose/permute, axis transforms and materialization exist. Keep advanced indexing, negative strides and overlapping broadcast views out until a model/kernel requires them. |
| Dtypes | `tensor.hpp`, `operations.hpp` | EXTEND | Current supported types are float32, float64, int32 and int64. This is insufficient for many pretrained model files and memory-efficient inference. First choose the target model and required precision; then add the minimum necessary fp16/bfloat16/quantized representation without weakening current checked semantics. |
| Elementwise operations | `operations.hpp` | KEEP + EXTEND | Reuse broadcasting, promotion, checked integer arithmetic and unary/binary operation framework. Add only kernels required by model execution and autograd, with tests. |
| Reductions/statistics | `linalg.hpp` | KEEP + VALIDATE | sum, mean, variance, stddev, min/max exist. Verify semantics and stability against independent fixtures. |
| Matrix operations | `linalg.hpp` | KEEP + EXTEND | Vector/matrix/batched matmul and batch broadcasting exist. Optimize only after benchmarks on target CPU. Decompositions are not immediate inference blockers for decoder-only Transformer execution. |
| Autograd | `autograd.hpp` | KEEP + EXTEND | Reverse-mode graph and gradients for a useful subset exist. Expand only alongside operations/modules needed for training and LoRA. Add systematic finite-difference gradcheck. |
| Neural primitives | `nn.hpp` | KEEP + VALIDATE | Activations, softmax/log-softmax, LayerNorm, RMSNorm, attention and RoPE exist. Validate exact conventions, masks, shapes and numerical behavior against the selected architecture. |
| Modules | `modules.hpp` | KEEP + EXTEND | Linear, Embedding, LoRALinear, MultiHeadAttention, TransformerBlock and DecoderModel exist. This is a custom initial decoder, not proof of compatibility with Llama/Qwen/DeepSeek or another pretrained architecture. Add architecture/config mapping only for a selected target. |
| Losses | `losses.hpp` | KEEP + VALIDATE | MSE, BCE-with-logits and rank-2 multiclass cross entropy exist. Useful for initial training; test edge cases and gradients. |
| Optimizers | `optim.hpp` | KEEP + VALIDATE | SGD, Momentum, Adam, AdamW, StepLR, clipping and in-memory optimizer state snapshots exist. Binary persistence of optimizer state is absent. |
| Training helper | `training.hpp` | KEEP + EXTEND | `train_step` is a small helper, not a full trainer. Reuse it; add training orchestration only when datasets/checkpoint requirements are specified. |
| Dataset | `data.hpp`, `dataset.hpp` | CORRECT / INTEGRATE | Two APIs coexist: generic `TensorDataset<Feature,Target>` and legacy double-only `Dataset`. The umbrella `rcc.hpp` includes `dataset.hpp`, not `data.hpp`. `test_dataset.cpp` exists but is not registered in the current CMake test list. Consolidate around the generic implementation after checking compatibility; do not maintain parallel implementations without a reason. |
| KV cache | `runtime.hpp` | KEEP + EXTEND | Fixed-capacity cache exists and has tests. Add generation-boundary checks, cache lifecycle and context policy as required by selected architecture. |
| Generation/sampling | `modules.hpp`, `sampling.hpp` | KEEP + EXTEND | Incremental generation and greedy/temperature/top-k/top-p/repetition penalty exist. Current decoder generation is single-prompt; no batching, beam search or robust context-window policy. |
| Model checkpoint | `checkpoint.hpp` | KEEP + EXTEND | Versioned custom parameter checkpoint supports float32/float64. It is not GGUF or Safetensors. Full optimizer/scheduler/RNG/trainer state persistence is absent. |
| Tensor serialization | `serialization.hpp` | KEEP + VALIDATE | Internal tensor serialization exists. It is not an external model format loader. Review format/version/error guarantees separately. |
| External tokenizer | None identified | IMPLEMENT | Required for text-prompt inference. Select the tokenizer based on the chosen model; exact vocabulary, normalization, merges, special tokens and test vectors must match. |
| External model loader | None identified | IMPLEMENT | No GGUF/Safetensors loader identified. Choose one format from the target model's actual artifacts. Implement bounds-checked parsing and map tensors to RCC modules. |
| Model config/weight mapping | None identified | IMPLEMENT | Need explicit architecture config parsing, tensor-name mapping, shape/dtype validation and unsupported-feature rejection. |
| Quantization / low precision | None identified in Tensor dtypes | EXTEND after target selection | Do not add a broad quantization framework prematurely. Choose the exact weight type/quantization required by the first model. |
| CPU backend | Current scalar/portable path and 2D matmul fast path | KEEP + EXTEND | CPU is the active backend. Measure first; add cache blocking/SIMD/threading only where evidence shows value. |
| GPU backend | None identified | DEFER | Not required to establish a first CPU inference path. Keep interfaces extensible without prematurely adding CUDA abstractions. |
| CMake/package | `CMakeLists.txt` | KEEP + CORRECT | C++17 interface library and install/export package exist. Review umbrella-header completeness and consumer tests as part of integration cleanup. |

## 4. Confirmed integration findings

### A2-INT-001 — Dataset APIs are duplicated

- `data.hpp` provides a generic `TensorDataset<Feature, Target>` supporting arbitrary rank and indexed/shuffled batches.
- `dataset.hpp` provides a separate double-only `Dataset` and `Batch`.
- `rcc.hpp` includes `dataset.hpp`, not `data.hpp`.
- `tests/test_data.cpp` is registered; `tests/test_dataset.cpp` is present but not in the CMake suite list.

**Decision:** retain the generic typed dataset as the likely canonical API, verify existing consumers, then consolidate. Do not delete the legacy API until compatibility impact is checked.

### A2-INT-002 — Umbrella header does not expose all current public capabilities

`rcc.hpp` currently includes core math, autograd, layers/modules indirectly, optimizers, training helper, legacy dataset, serialization and losses. It does not directly include `data.hpp` or `checkpoint.hpp`. Runtime/sampling arrive indirectly through `modules.hpp`.

**Decision:** define and test the intended public umbrella surface. Include canonical data/checkpoint APIs and explicit module dependencies where appropriate. Add a consumer test that compiles every documented public entry point.

### A2-SCOPE-001 — Active scope documentation conflicts with the C++-only goal

The previous scope and roadmap describe an idiomatic Python API, bindings and wheels. That is not the user's current objective.

**Decision:** update `docs/ai-engine-scope.md` to make C++ the only runtime/API target and mark the Python API roadmap as historical/superseded. Python remains an external development/reference tool only.

## 5. Required capabilities for first practical external-model inference

Priority is not to implement every missing feature. Select one real model and support only the path it requires.

1. Select a concrete model artifact and architecture.
2. Identify its exact tokenizer and produce reference tokenization fixtures.
3. Identify its weight format and numeric representation.
4. Implement a safe loader for that format.
5. Map loaded tensor names/shapes to existing RCC modules, extending modules only where required.
6. Add missing dtype/quantization support required by those actual weights.
7. Define model context, RoPE parameters, attention masks, KV cache and stop-token behavior from the model configuration.
8. Compare intermediate tensors/logits and generated tokens against an independent reference.
9. Run end-to-end CPU inference using the real files and measure memory/latency.

Do not claim compatibility with a model family from a toy DecoderModel test.

## 6. Training/fine-tuning assessment

A small training path already exists and is worth retaining. The current work is sufficient to continue testing Linear, decoder and LoRA examples, but not to claim complete fine-tuning support.

Before practical LoRA on a pretrained model, the external model loader, architecture mapping, target dtype, frozen-base behavior, adapter serialization and real-model forward/backward comparison must all work.

QLoRA is deferred until a concrete quantization format and a validated LoRA training path exist.

## 7. CI evidence

For inspected HEAD `eb6c7cd1d73f4bcbb450e29c45698cec5d512197`, GitHub Actions run `50351255113` completed successfully.

- Debug job: CMake configured with ASan/UBSan, all targets built, CTest succeeded.
- Release job: CMake configured, all targets built, CTest succeeded.

This is remote CI evidence for this commit. It is not a local run on the user's machine, nor does it prove external-model compatibility or completeness beyond the registered tests.

## 8. A2 decisions and recommended order

1. **Integration cleanup:** resolve A2-INT-001 and A2-INT-002; update active scope docs.
2. **Choose the first real inference target:** model, tokenizer, artifact format, architecture, dtype and context.
3. **External inference path:** tokenizer → loader → config/weight mapping → model forward → KV cache → sampling.
4. **Differential validation:** fixtures for tokenizer IDs, intermediate activations, logits and generation.
5. **Training extension:** only the training/autograd/LoRA additions required by the selected model.
6. **Performance/backend work:** benchmark first; defer GPU until a justified requirement exists.

## 9. A2 conclusion

RCC is not a blank project. It already contains substantial reusable C++ foundations for tensor math, reverse-mode autograd, neural primitives, a small decoder, training components and incremental generation.

The most important current gap is not another generic neural-network layer: it is the bridge from real pretrained model artifacts and text to the existing decoder runtime. That bridge consists of tokenizer, format loader, architecture/configuration mapping and the precise dtype/quantization needed by one chosen model.

A2 is complete as a static assessment and prioritization document. Integration cleanup and external-model implementation are subsequent work items; no code capability is marked production-ready by this assessment.
