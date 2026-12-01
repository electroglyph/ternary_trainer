# Bonsai PTQ1_0 trainer

Train selected tensors of Prism Ternary Bonsai 2.5 27B directly from its dense-trit GGUF. The input GGUF is memory-mapped and supplies the decoder, tokenizer and initial trits. The package exposes a Hugging Face causal LM, optimizer utilities and a verified GGUF writer. You choose the objective and training loop.

## Install

Use a Python environment with a CUDA-enabled PyTorch build that supports your GPU. From this directory, install the project with `python -m pip install -e '.[cuda,test]'`. Install TRL separately if your chosen trainer uses it. The integration smoke also uses TRL.

The local runtime checks use the built Prism fork at `/home/anon/prism`, commit `43f31f400c66dd44ce52a044119db77c271fed06`. The project can load and train without the fork. Runtime verification needs the fork's headers, shared libraries and a C++ compiler. MTP verification uses its `llama-server` bound to loopback.

## Model and optimizer

```python
import torch

from bonsai_trainer import BonsaiForCausalLM, install_projection, parameter_groups

source = "/home/anon/LLM/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    source,
    device="cuda",
    trainable=["blk.0.ffn_down.weight"],
    train_codes=True,
    train_scales=False,
    precision="bfloat16",
)
model.gradient_checkpointing_enable()

optimizer = torch.optim.AdamW(
    parameter_groups(model, shadow_lr=0.003),
    betas=(0.9, 0.99), eps=1e-8, foreach=False,
)
install_projection(optimizer, model)

# A model call returns differentiable logits for your objective.
# Tokenizer-generated masks distinguish actual padding from the padding token ID.
batch = tokenizer(
    ["A training example with several tokens.", "A shorter example."],
    padding=True, return_tensors="pt",
).to("cuda")
output = model(**batch, use_cache=False)
logits = output.logits
# Passing labels=batch["input_ids"] also computes the default next-token loss.
```

Pass the model, tokenizer and optional optimizer to your caller. The model supports full-sequence token IDs, an ordinary left- or right-padding mask, increasing text position IDs, and labels with ignore index `-100`. Disable packing and cached generation in the caller. The packed embedding and LM head are callable modules. Integrations that require a dense `.weight`, patch a fused LM head, or perform online generation need a separate adapter. Use the explicit `precision` option for projection compute and keep model parameters in FP32. The model supports an external autocast context, with FP32 recurrence, normalizations and rotations.

The reference path supports single-device training and explicit tensor selection. CUDA keeps frozen matrices packed and decodes tiles for the forward and input-gradient calculations. Use `resident=False` to stream frozen tiles from host memory at the cost of throughput. Full-model AdamW needs roughly 430 GB just for shadow weights, gradients and moments, before scales, activations and temporary allocations. Sharded full-model training and distributed checkpointing need separate implementation and validation. The supplied MTP block is preserved in the inference file and Prism runs it during deployment.

### Pick training parameters

- Start with one FFN projection, BF16 projection compute, AdamW betas `(0.9, 0.99)`, epsilon `1e-8`, zero weight decay and global norm clipping at `1.0`. Use `bonsai-ptq inspect` to find tensor names and estimate shadow optimizer memory. Start at 128 tokens on this GPU and profile the full backward pass before increasing sequence length.
- Compare code-only LR pilots at `0.001`, `0.003` and `0.01` with the same data order, up to 1,000 updates each, and 20 warmup updates. A trit initialized at an integer needs about half a unit of shadow motion for its first flip. Track the first flips and held-out loss. A synchronized wave of flips can raise loss sharply. Reduce the LR and resume from the last stable checkpoint if that happens. The calibrated SGD used in the smoke is a fixed-batch engineering test.
- Test scale learning separately. `bonsai-ptq pilot-params SOURCE --tensor NAME` computes each suggested initial absolute scale LR as `0.001 × median positive source scale`. Pass `train_scales=True` to enable it. Shadow and scale groups are independent. Compare frozen-scale, scale-only and joint runs when tuning.
- For a token-mean objective, multiply each microbatch mean by `target_count(labels, attention_mask)` before backward. Sum counts over the accumulation window and normalize gradients once with `normalize_token_gradients`, after AMP unscale and before clipping. Skip the optimizer and scheduler on an empty window. With ordinary DDP-averaged gradients the helper expects a global count and the rank count as `ddp_world_size`. The optimizer projection hook belongs on the underlying non-fused optimizer and runs on a successful step.
- Evaluate from step zero. Choose checkpoints by your held-out validation metric and report hard-code flips, scale changes, gradient norms and peak memory. A synthetic overfit establishes that training changes the deployed weights. Task improvement requires disjoint evaluation examples and a deployment metric.

## Checkpoints and export

Save at a completed update while the model is quiescent.

```python
model.save_pretrained("run/checkpoint")
torch.save(optimizer.state_dict(), "run/optimizer.pt")

restored = BonsaiForCausalLM.from_pretrained("run/checkpoint", source=source, device="cuda")
# Recreate the optimizer against restored.parameters() and load its state.
# Your caller also owns scheduler state, RNG and data progress.
restored.export_ptq1_gguf("run/trained.gguf")
```

The default source is recorded in the model checkpoint. Provide `source=` to reopen a moved copy with the same SHA-256. If your trainer has its own resume routine, first restore or authenticate the model with `from_pretrained` before handing that trainer the checkpoint path.

For deployment validation before the file is published, use the CLI export with `--prism`. The exporter writes to a temporary file in the destination directory, checks every selected row and all immutable regions, runs the requested runtime check, and atomically publishes the result.

```bash
bonsai-ptq export run/checkpoint run/trained.gguf --prism /home/anon/prism --mtp
bonsai-ptq verify run/checkpoint run/trained.gguf --prism /home/anon/prism --torch-device cuda --mtp
bonsai-ptq diagnostics run/checkpoint
```

`verify` compares source and export descriptors, immutable bytes, hard trits and binary16 scale bits. The runtime check runs fresh Prism processes through prefill and incremental decode, and compares checkpoint and GGUF logits on the identical PyTorch path when `--torch-device` is set. `--mtp` reports generated, drafted and accepted tokens for a fixed prompt. Pass `--prompt` to choose another fixture.

For a paired language-modeling check, make a JSONL fixture with `input_ids` per evaluation example and an optional `group` for examples sharing a document or task. Pick the minimum meaningful gain before tuning.

```bash
bonsai-ptq evaluate SOURCE.gguf run/trained.gguf test.jsonl \
  --prism /home/anon/prism --minimum-nll-gain 0.02
```

The evaluator scores the same IDs in the same Prism backend, uses a token-weighted NLL, and bootstraps independent groups. Run it on a separate retention fixture to measure general-domain regressions. For a task-specific objective, score original and exported GGUFs with your task evaluator and apply the same paired comparison.

## Rotations and numerical checks

For a folded projection the row input is multiplied by the fixed signs, then transformed with normalized 1024-wide Sylvester Walsh–Hadamard blocks. The embedding uses the inverse order after lookup. Gated DeltaNet uses the original tiled head order through its convolution, decay and recurrence, then converts to grouped order at the folded `ssm_out` projection. GGUF export writes those same stored-basis trits and scales.

The full smoke compares the PyTorch FP32 path to Prism, whose packed dot products can use different activation rounding. Require exact equality for decoded trits, scale bits, unchanged bytes and PyTorch-to-PyTorch reimport logits.

## Reproduce the smoke tests

Run from this directory. Use an output directory with room for the candidate, temporary verification copies and checkpoints.

```bash
export BONSAI_GGML_BASE=/home/anon/prism/build/bin/libggml-base.so
source_gguf=/home/anon/LLM/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
python -m pytest -q
python tests/smoke_3090.py "$source_gguf" smoke --prism /home/anon/prism
python tests/smoke_integration.py "$source_gguf" smoke
```

The scripts write their full-model and integration results to the chosen output directory. These runs use fixed smoke fixtures. Use the task evaluation above to measure generalization.

For residual-direction methods, call `model.last_token_residuals(ids, layers=[16, 32])` with one unpadded token vector on the model device. It returns the final token's FP32 post-block residual at each requested zero-based layer and stops at the deepest requested block.

## Publishing

Register a PyPI trusted publisher for project `bonsai-ptq-trainer`, owner `electroglyph`, repository `ternary_trainer`, workflow `publish.yml` and environment `pypi`. For the first release use the [pending publisher form](https://pypi.org/manage/account/publishing/).

Push a Git tag matching the version in `pyproject.toml`, for example with `git tag v0.1.0` and `git push origin refs/tags/v0.1.0`. GitHub Actions builds both distributions, checks their metadata, tests the wheel on CPU and uploads the tested artifacts to PyPI. For each subsequent release, bump the project version before tagging.
