# Bonsai ternary GGUF trainer

Train selected PTQ1_0 or TQ1_0 matrices in Prism-rotated hybrid GGUF checkpoints. The existing `from_ptq1_gguf` and `export_ptq1_gguf` methods preserve the source encoding. The examples below use PTQ1_0.

TQ1_0 uses 256 trits per scale. Starting with 0.7.1, recurrent blocks with TQ1_0 QKV projections add epsilon to the squared norm before taking the square root, matching the supported reference runtime. PTQ1_0 blocks retain the norm floor. Explicit-post rotations apply signs after the transform. Q2_K embeddings and Q3_K output heads are frozen. Resident mode caches the decoded head in compute precision. Use `resident=False` for tiled decoding. External runtime verification requires a build that understands the checkpoint’s rotation metadata.

## Install from PyPI

Install [bonsai-ptq-trainer](https://pypi.org/project/bonsai-ptq-trainer/) with Python 3.10 or newer. For the GPU examples below, use CUDA-enabled PyTorch and choose one command for your training loop.

| Training loop | Install |
| --- | --- |
| PyTorch | `python -m pip install "bonsai-ptq-trainer[cuda]"` |
| Transformers Trainer | `python -m pip install "bonsai-ptq-trainer[cuda,trainer]"` |
| TRL | `python -m pip install "bonsai-ptq-trainer[cuda,trl]"` |
| Unsloth | `python -m pip install "bonsai-ptq-trainer[cuda,unsloth]"` |

For the base package, run `python -m pip install bonsai-ptq-trainer`. Check the installation with `bonsai-ptq --help`.

Use separate environments for Unsloth and standalone TRL if you want the latest compatible releases of each.

## Deletion tuning

Install this checkout with `python -m pip install ".[cuda]"`. [Lu et al.](https://arxiv.org/abs/2611.10866) train a sigmoid mask and keep only coefficients whose logits are positive at inference. Here the mask acts on stored ternary gate coefficients in the rotated basis. Calibration ranks only nonzero weights using the norm of each rotated input channel.

```python
import torch
from bonsai_trainer import BonsaiForCausalLM
from bonsai_trainer.deletion import calibrate, retention_backward

model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    "base.gguf", device="cuda", trainable=["blk.46.ffn_gate.weight"],
    deletion=True, train_codes=False, train_scales=False,
)
# Each prompt is one unpadded 1-D CUDA tensor of token IDs.
calibrate(model, prompts, eta=1 / 2048)
model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0)
for step, batch in enumerate(batches):
    for gate in model.deletion_gates.values():
        gate.alpha = 100 + 900 * step / max(1, len(batches) - 1)
    optimizer.zero_grad(set_to_none=True)
    model(**batch, loss_chunk_size=512).loss.backward()
    retention_backward(model, 1e-5)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()

model.eval()
report = model.export_ptq1_gguf("masked.gguf")
```

Run calibration once on the fresh model. Call `retention_backward` once per update after accumulating task gradients. Evaluation and export apply a hard mask. The export verifier checks that each masked gate coefficient retains its original value or becomes zero, gate scale bits match, and bytes outside the selected tensors remain unchanged.

### Train the LM head alongside deletion masks (0.6.0)

Select `output.weight` to fine-tune the untied LM head directly in PTQ1_0 while learning gate masks. Use this construction and optimizer in the loop above, keeping calibration before the first update.

```python
from bonsai_trainer import projected_adamw

model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    "base.gguf", device="cuda", trainable=["blk.46.ffn_gate.weight", "output.weight"],
    deletion=True, train_codes=True, train_scales=True,
)
calibrate(model, prompts, eta=1 / 2048)
model.train()
optimizer = projected_adamw(model, mask_lr=5e-4, shadow_lr=0.003, scale_relative_lr=0.001)
```

With deletion enabled, `train_codes` and `train_scales` control only the head. Enable either or both when selecting it. The optimizer multiplies `scale_relative_lr` by the median positive source scale. Only gate masks receive calibration, sharpness updates and the retention penalty. Export rounds head codes and scales and verifies both against the trained values. Input embeddings stay frozen.

For head-only training use `trainable="output.weight"` with `deletion=False` and skip the mask operations.

## Parallel microbatches (0.4.0)

Pass a tensor shaped `[batch, sequence]`. Each row has independent attention, convolution history and recurrent state. The trainer evaluates the backbone once per microbatch. Rows can use left or right padding. Supply a binary `attention_mask` and set prompt labels to `-100`. Group similar lengths together to reduce padding work. Sequence packing and position resets remain unsupported.

For training on a large vocabulary, `loss_chunk_size=512` evaluates at most 512 supervised positions per vocabulary projection and recomputes those scores in backward. This trades compute for memory. It requires labels and returns `loss` with `logits=None`. Omit the argument for full logits, including during generation or evaluation that needs scores.

To compare microbatch sizes at the same effective batch, first choose the examples for one optimizer update. Split them into microbatches that fit the GPU. For example, with a model and optimizer from the PyTorch example below, let `batches` be a list of padded dictionaries for one update, already on the model device.

```python
import torch
from bonsai_trainer import target_count

def update(model, optimizer, batches):
    count = sum(int(target_count(b["labels"], b["attention_mask"])) for b in batches)
    if not count:
        return
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for batch in batches:
        model(**batch, num_items_in_batch=count, loss_chunk_size=512).loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
```

The shared denominator gives each supervised token equal weight, including in a short final microbatch. Batched kernels can round differently, especially with BF16.

## Train GGUF weights directly for 10 steps

Copy any one example into a fresh Python script and replace `/path/to/model.gguf` with your GGUF path. Each script loads the model and tokenizer, trains on two sample texts, and saves a checkpoint to `run/checkpoint`.

Run `bonsai-ptq inspect /path/to/model.gguf` to list trainable tensors. Start with one projection on one GPU. Set `train_scales=True` to update scales alongside the ternary codes. If GPU memory is tight, pass `resident=False` to stream frozen weights from the CPU.

### PyTorch

```python
from bonsai_trainer import BonsaiForCausalLM, projected_adamw

model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    "/path/to/model.gguf",
    device="cuda",
    trainable=["blk.0.ffn_down.weight"],
    train_scales=False,
)
texts = ["The train arrived at noon.", "We walked home from the station."]

model.train()
optimizer = projected_adamw(model)
batch = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)

for step in range(1, 11):
    optimizer.zero_grad()
    loss = model(**batch, labels=labels).loss
    loss.backward()
    optimizer.step()
    print(f"step {step} loss {loss.item():.4f}")

model.save_pretrained("run/checkpoint")
```

### Transformers Trainer

Wrap the collator with `CausalLabelCollator` so Trainer counts only predictable targets across gradient accumulation steps, including left-padded batches and older Transformers versions that count the first label. The SFT helpers apply this automatically. For prompt–completion data, use an inner collator that preserves your prompt masks. The language-modeling collator below builds fresh labels for plain text.

```python
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments
from bonsai_trainer import BonsaiForCausalLM, CausalLabelCollator, projected_adamw

model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    "/path/to/model.gguf",
    device="cuda",
    trainable=["blk.0.ffn_down.weight"],
    train_scales=False,
)
texts = ["The train arrived at noon.", "We walked home from the station."]

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="run", max_steps=10, logging_steps=1, report_to="none"),
    train_dataset=[tokenizer(text) for text in texts],
    data_collator=CausalLabelCollator(DataCollatorForLanguageModeling(tokenizer, mlm=False)),
    optimizers=(projected_adamw(model), None),
)
trainer.train()

model.save_pretrained("run/checkpoint")
```

### TRL

```python
from datasets import Dataset
from trl import SFTConfig
from bonsai_trainer import BonsaiForCausalLM, make_sft_trainer

model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    "/path/to/model.gguf",
    device="cuda",
    trainable=["blk.0.ffn_down.weight"],
    train_scales=False,
)
texts = ["The train arrived at noon.", "We walked home from the station."]

trainer = make_sft_trainer(
    model, tokenizer,
    train_dataset=Dataset.from_dict({"text": texts}),
    args=SFTConfig(
        output_dir="run", max_steps=10, logging_steps=1, learning_rate=0.003,
        packing=False, padding_free=False, report_to="none",
    ),
)
trainer.train()

model.save_pretrained("run/checkpoint")
```

### Unsloth

```python
import unsloth
from datasets import Dataset
from trl import SFTConfig
from bonsai_trainer import BonsaiForCausalLM, make_unsloth_trainer

model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    "/path/to/model.gguf",
    device="cuda",
    trainable=["blk.0.ffn_down.weight"],
    train_scales=False,
)
texts = ["The train arrived at noon.", "We walked home from the station."]

trainer = make_unsloth_trainer(
    model, tokenizer,
    train_dataset=Dataset.from_dict({"text": texts}),
    args=SFTConfig(
        output_dir="run", max_steps=10, logging_steps=1, learning_rate=0.003,
        warmup_steps=0, lr_scheduler_type="constant",
        packing=False, padding_free=False, report_to="none",
    ),
)
trainer.train()

model.save_pretrained("run/checkpoint")
```

Both SFT helpers use projected AdamW and expect padded batches with the default NLL loss. Cached generation and sequence packing are unsupported. Standalone TRL uses Bonsai's loss, so fused-head entropy and token accuracy metrics are unavailable.

## Export the checkpoint

The exported GGUF is a standalone model. Keep the original GGUF for checkpoint reloads and verification, which check its SHA-256.

```bash
bonsai-ptq diagnostics run/checkpoint
bonsai-ptq export run/checkpoint trained.gguf
bonsai-ptq verify run/checkpoint trained.gguf
```

The FP32 training weights can move for many steps before any ternary code flips. Use `diagnostics` to see how many codes and scales changed.

To reload the weights, use `BonsaiForCausalLM.from_pretrained("run/checkpoint", device="cuda")`. Pass `source="/new/path/model.gguf"` if you moved the original file. For a full training resume, also restore your optimizer, scheduler and data position.

Run `bonsai-ptq --help` for all commands, including Prism runtime verification and paired evaluation.

## Evaluate held-out tokens with Prism

Use `bonsai-ptq evaluate base.gguf trained.gguf heldout.jsonl --prism ~/prism --minimum-nll-gain 0` to compare a trained GGUF to its source. Provide one unpadded sequence per line. The probe scores next tokens in bounded chunks. The first position has no preceding prediction.

```json
{"input_ids":[10,11,12,13,14],"labels":[-100,-100,-100,13,14],"group":"story-7"}
```

Omit `labels` to score the whole sequence. To score a completion, copy the input IDs and replace ignored tokens with `-100`. Provide a common string or integer `group` for related examples so the confidence interval resamples them together. Ungrouped examples are independent.

## License

[BSD 3-Clause](LICENSE) © 2026 electroglyph
