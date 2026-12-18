# RCC Numeric

RCC Numeric is an independent C++17 tensor and AI-compute engine with a planned Python API. Its goal is to provide the numerical core for model inference, training and fine-tuning without making NumPy a runtime dependency.

> **Status: experimental prototype.** The C++ tensor engine, initial reverse-mode autograd, training primitives, a small Transformer decoder and CPU inference path are under development. The Python package/bindings, external pretrained-model compatibility and production performance are not yet established.

## Current capabilities

- Multidimensional tensors, views, strides, broadcasting and shape operations.
- Explicit checked dtype conversions across float32, float64, int32 and int64; integer elementwise arithmetic, matmul and sums detect overflow.
- Reductions and vector/matrix/batched matrix multiplication.
- CPU fast path for contiguous 2D matrix multiplication.
- Reverse-mode autograd and gradients for core neural operations.
- Losses: MSE, BCE with logits and multiclass cross entropy.
- Optimizers: SGD, Momentum, Adam and AdamW; StepLR and global gradient clipping.
- Linear, Embedding, LoRA, LayerNorm, RMSNorm, MultiHeadAttention and TransformerBlock.
- Small DecoderModel with incremental KV-cache generation.
- Greedy, temperature, top-k, top-p and repetition-penalty sampling.
- Versioned float32/float64 parameter checkpoints; in-memory optimizer and StepLR state snapshots (binary training-state persistence remains pending).
- Typed TensorDataset with sequential batching and reproducible shuffled indices.

## Build and test

Requirements: a C++17 compiler (GCC 13+ recommended), ICU4C development libraries (`uc` and `i18n`) and `pkg-config` for the direct test scripts. On Ubuntu/Debian: `sudo apt-get install libicu-dev pkg-config`.

CMake build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Check that every public header compiles independently:

```bash
sh tests/check_headers.sh
```

Run all registered test suites directly:

```bash
sh tests/run_all.sh
```

Run all test suites with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
sh tests/run_sanitizers.sh
```

Verify installation and consumption through `find_package`:

```bash
sh tests/test_cmake_package.sh
```

Run the standalone CPU matrix multiplication benchmark:

```bash
sh benchmarks/run_matmul.sh
```

## Install and consume with CMake

Install RCC to a chosen prefix:

```bash
cmake --install build --prefix /path/to/rcc-install
```

A consumer project can then use the exported target:

```cmake
find_package(rcc_numeric 0.2 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE rcc::numeric)
```

Set `CMAKE_PREFIX_PATH` to the installation prefix when it is not in a standard CMake package location.

## Roadmap and documentation

- [Complete roadmap: C++ Core to Python AI API](docs/python-ai-parity-roadmap.md)
- [Initial RCC Core audit](docs/rcc-core-audit.md)
- [RCC Core API and mathematical contracts](docs/rcc-core-api-contracts.md)
- [RCC Core memory and storage audit](docs/rcc-core-memory-audit.md)
- [Detailed RCC Core remaining-work checklist](docs/rcc-core-remaining-checklist.md)
- [A3 report: Tensor, shapes and views](docs/rcc-core-a3-tensor-shapes-views.md)
- [AI engine scope and remaining work](docs/ai-engine-scope.md)
- [Qwen3-0.6B tokenizer A4.2 contract and differential oracle](docs/rcc-qwen3-tokenizer-a4-2-contract-2026-12-18.md)
- [Qwen3-0.6B Safetensors loader A4.3](docs/rcc-qwen3-loader-a4-3-2026-12-18.md)
- [Numerical contracts and exceptional-value behavior](docs/numerical-contracts.md)
- [AI quick start](docs/quickstart-ai.md)
- [Linear algebra report](docs/linalg-stage-report.md)
- [Autograd report](docs/autograd-stage-report.md)
- [Training report](docs/training-stage-report.md)
- [Inference runtime report](docs/runtime-stage-report.md)

## Current limitations

- No Python package or bindings yet.
- Initial Safetensors metadata reader, BF16/F32-to-float reader and Qwen3 tensor-map validator are under development; full transactional model loading and GGUF remain pending.
- Qwen3 tokenizer passed 54 local differential cases; broader Unicode/property coverage remains ongoing.
- No GPU backend, SIMD kernels or parallel CPU execution.
- Checkpoints currently store model parameters only; optimizer/scheduler snapshots are available in memory, but exact persisted training resume is not yet implemented.
- LoRA is an initial implementation; QLoRA is not implemented.
- The decoder is a small reference implementation, not yet validated against a production pretrained model.

Do not infer production readiness or compatibility with external models from the presence of these APIs. Every capability still requires numerical, memory-safety, integration and target-hardware validation.

## Tokenizer dependency

The Qwen3 tokenizer uses ICU4C (`uc` and `i18n`) for Unicode NFC normalization and Unicode-aware pre-tokenization. On Ubuntu/Debian install it with `sudo apt-get install libicu-dev pkg-config` before configuring CMake or running the direct test scripts.
