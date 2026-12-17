# RCC training primitives stage report

## Delivered

### Losses: `include/rcc/losses.hpp`

- Mean squared error (MSE), composed from differentiable tensor operations.
- Binary cross entropy with logits, using a numerically stable softplus expression.
- Multiclass cross entropy for rank-2 logits and integer class indices.
- Backward rules for BCE and multiclass cross entropy.

### Optimizers: `include/rcc/optim.hpp`

- SGD.
- Momentum.
- Adam with bias correction.
- AdamW with decoupled weight decay.
- StepLR scheduler and global gradient norm clipping.
- Typed TensorDataset with sequential and reproducibly shuffled index batches, including partial final batches.
- Parameter validation, explicit `zero_grad()` and rejection of non-finite gradients before optimizer updates.
- Detached `state_dict()` / `load_state_dict()` snapshots for SGD, Momentum, Adam and AdamW. Momentum buffers, Adam moments, bias-correction step counters and optimizer hyperparameters are included.
- StepLR snapshots include epoch, step interval, decay factor and current optimizer learning rate. Restore validates state before changing the scheduler or optimizer.

Optimizers operate on floating-point `Variable<T>` parameters. They require all supplied parameters to have gradient tracking enabled.

## Modules and checkpointing

- `include/rcc/modules.hpp` provides trainable `Linear` and `Embedding` modules.
- MultiHeadAttention and TransformerBlock combine projections, RoPE, causal attention, LayerNorm, residual connections and GELU.
- LoRALinear freezes its base Linear weights and trains only low-rank adapter matrices; zero-initialized B makes the initial adapter a no-op.
- DecoderModel provides a small trainable decoder forward path and greedy inference generation.
- Embedding backward accumulates repeated token indices into the same weight rows.
- `include/rcc/checkpoint.hpp` saves and loads versioned float32/float64 parameter files in little-endian form. Loading validates the complete file and all parameter shapes before modifying any destination parameter.
- Parameter checkpoints still save model values only. Optimizer/scheduler snapshots are currently in-memory APIs; binary persistence and end-to-end exact resume remain pending.

## Current training capabilities

End-to-end regressions train a Linear layer, a tiny causal DecoderModel with Cross Entropy, and a LoRALinear adapter while checking that its base weights remain frozen. The decoder test also checks forward logits, greedy generation and finite gradients.

RCC can now express a basic training loop:
1. Build a differentiable computation from `Variable<T>` values.
2. Compute MSE/BCE/cross-entropy loss.
3. Call backward to accumulate gradients.
4. Update parameters with SGD, Momentum, Adam or AdamW.
5. Clear gradients and repeat.

## Limitations

- Dataset support provides typed sequential batches and deterministic seeded shuffling; asynchronous prefetch and file-backed dataset readers remain pending.
- Checkpoint serialization covers parameter values only; optimizer/scheduler snapshot APIs exist, but binary persistence and exact resume are still pending.
- StepLR and global gradient clipping are implemented; other scheduler policies remain pending.
- No mixed-precision loss scaling.
- Autograd is not yet complete for every forward operation.
- Optimizers are initial CPU implementations, not fused or parallel kernels.

## Tests and validation

Dedicated tests cover loss values and gradients, optimizer parameter updates, and loss reduction on a small scalar regression problem. The test suite is integrated into `tests/run_all.sh`; dedicated ASan/UBSan CI jobs are configured for losses and optimizers.

The latest branch-head CI result must be checked before declaring this stage validated. No local execution on the user's machine has been performed.

## Next work

1. Validate the current branch head with a functioning CI run and investigate any compiler, runtime or sanitizer failures.
2. Add a versioned training-checkpoint container that atomically persists model parameters, optimizer moments/counters, scheduler state and RNG state for exact training resumption.
3. Add batch prefetch and file-backed dataset readers.
4. Add adapter-only LoRA checkpoints and validate save/load behavior.
5. Expand finite-difference checks and test training on representative datasets.
