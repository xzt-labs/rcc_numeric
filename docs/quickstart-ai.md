# RCC AI Engine — quick start

This guide demonstrates the current CPU prototype. It does not imply compatibility with arbitrary pretrained model files: the current `DecoderModel` is constructed in C++ and accepts token IDs directly.

## 1. Compile and run all tests

From the repository root:

```bash
sh tests/run_all.sh
```

The runner compiles and executes every registered C++17 suite in a temporary directory.

CMake build and CTest:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Build with sanitizers through CMake:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DRCC_ENABLE_SANITIZERS=ON
cmake --build build-asan -j2
ctest --test-dir build-asan --output-on-failure
```

Build the benchmark target with `-DRCC_BUILD_BENCHMARKS=ON`.

Run the core suites with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
sh tests/run_sanitizers.sh
```

Run the matrix multiplication benchmark separately:

```bash
sh benchmarks/run_matmul.sh
```

## 2. Decoder inference

```cpp
#include "rcc/modules.hpp"

#include <cstdint>
#include <vector>

int main() {
    rcc::DecoderModel<float> model(
        128,  // vocabulary size
        32,   // embedding dimension
        2,    // Transformer blocks
        4,    // attention heads
        64,   // feed-forward dimension
        123   // deterministic initialization seed
    );

    rcc::Tensor<std::int64_t> tokens({1, 3}, {4, 7, 9});
    const auto logits = model.forward_tensor(tokens);

    const auto greedy = model.generate_greedy({4, 7, 9}, 5);

    rcc::SamplingConfig<float> sampling;
    sampling.temperature = 0.8f;
    sampling.top_k = 20;
    sampling.top_p = 0.9f;
    const auto sampled = model.generate({4, 7, 9}, 5, sampling, 42);

    (void)logits;
    (void)greedy;
    (void)sampled;
}
```

The current generation path uses an incremental per-layer KV cache. Generation is single-prompt and greedy/top-k/top-p; tokenizer and external weight loaders are not included.

## 3. Train a tiny decoder

```cpp
#include "rcc/checkpoint.hpp"
#include "rcc/losses.hpp"
#include "rcc/modules.hpp"
#include "rcc/optim.hpp"

#include <cstdint>
#include <vector>

int main() {
    rcc::DecoderModel<float> model(32, 8, 1, 2, 16, 7);
    rcc::AdamW<float> optimizer(model.parameters(), 1e-3f);

    rcc::Tensor<std::int64_t> token_ids({1, 3}, {1, 2, 3});
    const std::vector<std::size_t> next_tokens{2, 3, 4};

    for (int step = 0; step < 10; ++step) {
        auto logits = model.forward(token_ids);
        auto flattened = rcc::reshape(logits, {3, 32});
        auto loss = rcc::cross_entropy(flattened, next_tokens);

        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
    }

    rcc::save_checkpoint("tiny_decoder.rcc", model.parameters());
}
```

This is a small API example, not a production language-model training recipe. The current checkpoint stores model parameters; optimizer moments and exact training-resume state are not yet serialized.

## 4. Fine-tuning a Linear layer with LoRA

```cpp
#include "rcc/modules.hpp"
#include "rcc/optim.hpp"

int main() {
    rcc::LoRALinear<float> layer(
        64,  // input features
        128, // output features
        8,   // adapter rank
        16.0f
    );

    rcc::Adam<float> optimizer(layer.parameters(), 1e-3f);
    // Build a loss from layer.forward(input), call backward(),
    // then optimizer.step() and optimizer.zero_grad().
}
```

The base Linear weights are frozen; only the low-rank adapter matrices are returned by `parameters()`.

## 5. Current boundaries

- No GGUF or Safetensors loader yet.
- No tokenizer.
- No GPU backend.
- No QLoRA.
- No optimizer-state checkpointing.
- The CPU backend and model runtime are initial implementations; benchmark them on the target machine before making performance claims.
