# RCC inference runtime stage report

## Delivered

- `include/rcc/runtime.hpp`: fixed-capacity key/value cache for tensors with layout `(batch, heads, sequence, head_dimension)`.
- `include/rcc/modules.hpp`: `DecoderModel<T>` combining token embeddings, Transformer blocks and a language-model output projection.
- Forward inference for batches of token IDs.
- Autoregressive generation for a single prompt using incremental KV-cache updates, with greedy, temperature, top-k, top-p and repetition-penalty sampling.
- Parameter enumeration for checkpoint save/load and training.
- A deterministic small decoder test covering logits, generation, and a complete backward pass through cross-entropy.

## Explicit limitations

- KV-cache generation currently supports one prompt at a time; batched generation and beam search are not implemented.
- No GGUF, Safetensors or other external model-format loader is implemented.
- No tokenizer is included; the runtime accepts integer token IDs.
- Sampling is implemented with deterministic seeding; beam search, contrastive decoding and batched generation are pending.
- No device/backend abstraction beyond the current CPU implementation is active.
- Context-window management, paged attention and cache eviction are not included.

## Validation

The module suite exercises a tiny decoder model, checks finite logits and gradients, and verifies generated token IDs remain within the vocabulary. The runtime suite tests KV-cache append, reads, capacity limits and reset. Both are included in the full test runner and have dedicated ASan/UBSan CI jobs.

The latest branch-head CI result must be checked before this stage is declared validated. No local execution on the user's machine has been performed.

## Next work

1. Validate the latest runtime and decoder changes with a functioning full CI run and sanitizers.
2. Add context-window limits and explicit cache-capacity handling at the generation API boundary.
3. Define an internal model-weight representation and implement one external format loader.
4. Implement and validate a tokenizer compatible with the selected model format.
5. Compare a supported pretrained model against an independent reference; only then claim external-model compatibility.
