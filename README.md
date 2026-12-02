# Bonsai PTQ1_0 trainer

Train selected tensors of Prism Ternary Bonsai 2.5 27B directly from its dense-trit GGUF. The input GGUF is memory-mapped and supplies the decoder, tokenizer and initial trits. The package exposes a Hugging Face causal LM, optimizer utilities and a verified GGUF writer. You choose the objective and training loop.

## Install

The PyPI distribution is `bonsai-ptq-trainer` and requires Python 3.10 or newer. It installs the `bonsai_trainer` Python module and the `bonsai-ptq` command. [PyPI package](https://pypi.org/project/bonsai-ptq-trainer/)

```bash
python -m pip install bonsai-ptq-trainer
bonsai-ptq --help
```

For GPU training on Linux, use a CUDA-enabled PyTorch build that supports your GPU and install the `cuda` extra for Triton.

```bash
python -m pip install 'bonsai-ptq-trainer[cuda]'
```

## Train a selected tensor

Put a compatible Prism Ternary Bonsai 2.5 27B `PTQ1_0` GGUF on disk. Use `inspect` to list packed tensors or pass `--tensor` to see the shape and estimated AdamW memory for a specific tensor.

```bash
bonsai-ptq inspect /path/to/model.gguf --tensor blk.0.ffn_down.weight
```

This CUDA example loads the model and tokenizer from the GGUF, runs one next-token training update, and saves a checkpoint. Set `source` to the path you inspected and replace the example text with your training data for a real run.

```python
import torch

from bonsai_trainer import BonsaiForCausalLM, install_projection, parameter_groups

source = "/path/to/model.gguf"
model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    source,
    device="cuda",
    trainable=["blk.0.ffn_down.weight"],
    train_codes=True,
    train_scales=False,
    precision="bfloat16",
)
model.gradient_checkpointing_enable()
model.train()

optimizer = torch.optim.AdamW(
    parameter_groups(model, shadow_lr=0.003),
    betas=(0.9, 0.99), eps=1e-8, foreach=False,
)
install_projection(optimizer, model)

batch = tokenizer(
    ["A training example with several tokens.", "A shorter example."],
    padding=True, return_tensors="pt",
).to("cuda")
labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
optimizer.zero_grad(set_to_none=True)
loss = model(**batch, labels=labels, use_cache=False).loss
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
print(f"Loss: {loss.item():.4f}")
model.save_pretrained("run/checkpoint")
torch.save(optimizer.state_dict(), "run/optimizer.pt")
```

Pass the model, tokenizer and optional optimizer to your caller. The model supports full-sequence token IDs, an ordinary left- or right-padding mask, increasing text position IDs, and labels with ignore index `-100`. Disable packing and cached generation in the caller. The packed embedding and LM head are callable modules. Integrations that require a dense `.weight`, patch a fused LM head, or perform online generation need a separate adapter. Use the explicit `precision` option for projection compute and keep model parameters in FP32. The model supports an external autocast context, with FP32 recurrence, normalizations and rotations.

The reference path supports single-device training and explicit tensor selection. CUDA keeps frozen matrices packed and decodes tiles for the forward and input-gradient calculations. Use `resident=False` to stream frozen tiles from host memory at the cost of throughput. Full-model AdamW needs roughly 430 GB just for shadow weights, gradients and moments, before scales, activations and temporary allocations. Sharded full-model training and distributed checkpointing need separate implementation and validation. The supplied MTP block is preserved in the inference file and Prism runs it during deployment.

For residual-direction methods, call `model.last_token_residuals(ids, layers=[16, 32])` with one unpadded token vector on the model device. It returns the final token's FP32 post-block residual at each requested zero-based layer and stops at the deepest requested block.

### Pick training parameters

- Start with one FFN projection, BF16 projection compute, AdamW betas `(0.9, 0.99)`, epsilon `1e-8`, zero weight decay and global norm clipping at `1.0`. Profile the full backward pass before increasing sequence length.
- Compare code-only LR pilots at `0.001`, `0.003` and `0.01` with the same data order, up to 1,000 updates each, and 20 warmup updates. A trit initialized at an integer needs about half a unit of shadow motion for its first flip. Track the first flips and held-out loss. A synchronized wave of flips can raise loss sharply. Reduce the LR and resume from the last stable checkpoint if that happens.
- Test scale learning separately. `bonsai-ptq pilot-params SOURCE --tensor NAME` computes each suggested initial absolute scale LR as `0.001 × median positive source scale`. Pass `train_scales=True` to enable it. Shadow and scale groups are independent. Compare frozen-scale, scale-only and joint runs when tuning.
- For a token-mean objective, multiply each microbatch mean by `target_count(labels, attention_mask)` before backward. Sum counts over the accumulation window and normalize gradients once with `normalize_token_gradients`, after AMP unscale and before clipping. Skip the optimizer and scheduler on an empty window. With ordinary DDP-averaged gradients the helper expects a global count and the rank count as `ddp_world_size`. The optimizer projection hook belongs on the underlying non-fused optimizer and runs on a successful step.
- Evaluate from step zero. Choose checkpoints by your held-out validation metric and report hard-code flips, scale changes, gradient norms and peak memory. A synthetic overfit establishes that training changes the deployed weights. Task improvement requires disjoint evaluation examples and a deployment metric.

## Checkpoints and export

The checkpoint records the source GGUF path. Pass `--source /path/to/model.gguf` if you moved the original file. The replacement must have the same SHA-256. Export the checkpoint and verify the exported file with the installed CLI.

```bash
bonsai-ptq export run/checkpoint run/trained.gguf
bonsai-ptq verify run/checkpoint run/trained.gguf
bonsai-ptq diagnostics run/checkpoint
```

`diagnostics` reports hard trit flips and scale changes relative to the source. The FP32 training weights can move for many updates before a hard trit flips in the exported GGUF.

To load the checkpoint in Python and export from there, use `from_pretrained` and `export_ptq1_gguf`. You can omit `source=` when the recorded path is still valid.

```python
restored = BonsaiForCausalLM.from_pretrained("run/checkpoint", source=source, device="cuda")
restored.export_ptq1_gguf("run/trained.gguf")
```

To resume training, recreate the optimizer with `parameter_groups(restored, ...)`, load its saved state, and reinstall the projection hook on the new optimizer. Your training loop also owns scheduler state, RNG state and data progress.

### Prism runtime verification

Add `--prism` to check the export in a built Prism checkout. Runtime verification needs Prism headers, shared libraries and a C++ compiler. MTP verification also uses Prism's `llama-server`. The exporter checks the temporary file and runs any requested runtime checks before moving it to the destination.

```bash
bonsai-ptq export run/checkpoint run/trained.gguf --prism /path/to/prism --mtp
bonsai-ptq verify run/checkpoint run/trained.gguf --prism /path/to/prism --torch-device cuda --mtp
```

`verify` compares source and export descriptors, immutable bytes, hard trits and binary16 scale bits. The runtime check runs fresh Prism processes through prefill and incremental decode, and compares checkpoint and GGUF logits on the identical PyTorch path when `--torch-device` is set. `--mtp` reports generated, drafted and accepted tokens for a fixed prompt. Pass `--prompt` to choose another fixture.

For a paired language-modeling check, make a JSONL fixture with `input_ids` per evaluation example and an optional `group` for examples sharing a document or task. Pick the minimum meaningful gain before tuning.

```bash
bonsai-ptq evaluate SOURCE.gguf run/trained.gguf test.jsonl \
  --prism /path/to/prism --minimum-nll-gain 0.02
```

The evaluator scores the same IDs in the same Prism backend, uses a token-weighted NLL, and bootstraps independent groups. Run it on a separate retention fixture to measure general-domain regressions. For a task-specific objective, score original and exported GGUFs with your task evaluator and apply the same paired comparison.

## Stored-basis rotations

For a folded projection the row input is multiplied by the fixed signs, then transformed with normalized 1024-wide Sylvester Walsh–Hadamard blocks. The embedding uses the inverse order after lookup. Gated DeltaNet uses the original tiled head order through its convolution, decay and recurrence, then converts to grouped order at the folded `ssm_out` projection. GGUF export writes those same stored-basis trits and scales.
