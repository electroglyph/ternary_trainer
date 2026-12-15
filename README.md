# Bonsai PTQ1_0 trainer

Train selected weights of Prism Ternary Bonsai 2.5 27B directly from a `PTQ1_0` GGUF. The file supplies the model and tokenizer. Frozen weights stay packed, and you can export your updates to a new GGUF.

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

## Parallel microbatches (0.4.0)

Pass a tensor shaped `[batch, sequence]`. Each row has independent attention, convolution history and recurrent state. The trainer evaluates the backbone once per microbatch. Rows can use left or right padding. Supply a binary `attention_mask` and set prompt labels to `-100`. Group similar lengths together to reduce padding work. Sequence packing and position resets remain unsupported.

For training on a large vocabulary, `loss_chunk_size=512` evaluates at most 512 supervised positions per vocabulary projection and recomputes those scores in backward. This trades compute for memory. It requires labels and returns `loss` with `logits=None`. Omit the argument for full logits, including during generation or evaluation that needs scores.

To compare microbatch sizes at the same effective batch, first choose the examples for one optimizer update. Split them into microbatches that fit the GPU. For example, with a model and optimizer from the LoRA example below, let `batches` be a list of padded dictionaries for one update, already on the model device.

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

The shared denominator gives each supervised token equal weight, including in a short final microbatch. Batched kernels can round differently, especially with BF16. Dropout draws can also change with batch shape.

## Train Null-Basis LoRA (0.3.0)

[NB-LoRA](https://arxiv.org/abs/2609.25618) constrains every adapter update to the low-energy input directions of a frozen model on a calibration corpus. This can reduce interference with reasoning. Check reasoning accuracy separately on held-out tasks. The spectral threshold measures activation energy, not the fraction of reasoning ability preserved.

### Prepare the calibration data

Generate reasoning traces with the **original** model and its thinking template. Record the actual token IDs, including the prompt and surrounding delimiters. Supply one unpadded sequence per JSONL line with a same-length binary mask. A 1 selects the input activation at that token, with no causal label shift. Mark reasoning tokens only. Each row must select at least one token. Keep validation examples separate. The CLI consumes traces you provide and does not generate them.

Example of the file format with illustrative IDs

```json
{"input_ids":[10,11,12,13,14,15],"reasoning_mask":[0,0,1,1,1,0]}
```

The paper used 512 anchors and 99% protected energy. Measure coverage on your own data. The following command writes an initialized, untrained NB-LoRA checkpoint and reports how much held-out activation energy remains in each allowed subspace.

```bash
bonsai-ptq calibrate-nb-lora ~/LLM/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf anchors.jsonl run/initial \
    --tensor blk.63.ffn_up.weight --tensor blk.63.ffn_down.weight \
    --energy 0.99 --rank 16 --alpha 32 --validation heldout.jsonl
```

Load `BonsaiForCausalLM.from_pretrained("run/initial", device="cuda")` to train from that checkpoint. You can also calibrate directly in Python. For the Python path, insert this after constructing a fresh LoRA model in the example below and **before** creating the optimizer, Trainer or distributed wrapper. Set `lora_dropout=0.0` for the CLI defaults. Calibration replaces the adapter parameters.

```python
import json
from bonsai_trainer import calibrate_nb_lora, nb_lora_residual_energy

with open("anchors.jsonl", encoding="utf-8") as rows:
    report = calibrate_nb_lora(model, (json.loads(s) for s in rows if s.strip()), energy=0.99)
with open("heldout.jsonl", encoding="utf-8") as rows:
    print(nb_lora_residual_energy(model, (json.loads(s) for s in rows if s.strip())))
print(report["modules"])
```

### What changes during training

- Each selected projection has its own fixed basis N. The trainer captures unrotated inputs with adapters disabled. It protects the leading directions of the uncentered second moment. If fewer than `rank` directions remain for any module, calibration fails before swapping adapters.
- Only B and C train. The effective input factor is `A = C @ N.T`. Optional dropout acts on the rank features. A compact Householder QR representation stores the orthogonal complement when the protected subspace is smaller. Otherwise the checkpoint stores N explicitly.
- Short samples use thin SVD. Larger samples accumulate FP32 Gram matrices on the CPU. Budget `4 * sum(input_width ** 2)` bytes of host memory plus eigensolver workspace and weights. One 17,408-wide down projection needs 1.13 GiB for its Gram matrix. Eight up/down pairs need 9.81 GiB. The resulting bases live on the model device during training. `--stream` only streams frozen model weights.
- `model.nb_lora` records the threshold, number of examples and selected tokens, anchor digest and per-module dimensions. `nb_lora_residual_energy` measures the ratio of projected to total squared input norm using the frozen model. Lower means stronger coverage of that sample. Use the same tokenization and sequence boundaries when comparing runs.
- Save and resume with the usual trainer checkpoint methods. They retain the fixed coordinates, C and B. Export folds C and N into an ordinary LoRA GGUF for Prism. Keep the training checkpoint for resuming. An exported adapter alone cannot reconstruct the constraint.

## Train a removable LoRA adapter

For the local checkout, install with `python -m pip install -e ".[cuda]"`. Set a positive `lora_rank` and choose packed projections by their exact GGUF names. The base codes and scales stay frozen. This example trains only on the assistant's prose and end token.

```python
from pathlib import Path
from bonsai_trainer import BonsaiForCausalLM, projected_adamw

source = Path.home() / "LLM/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
    source, device="cuda",
    trainable=["blk.63.ffn_up.weight", "blk.63.ffn_down.weight"],
    lora_rank=16, lora_alpha=32, lora_dropout=0.05,
)
optimizer = projected_adamw(model, lora_lr=5e-5)
prefix = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Write one line about a train."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
batch = tokenizer(prefix + "The last train had left." + tokenizer.eos_token,
                  add_special_tokens=False, return_tensors="pt").to("cuda")
prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
assert batch.input_ids[0, :len(prompt_ids)].tolist() == prompt_ids
labels = batch.input_ids.clone()
labels[:, :len(prompt_ids)] = -100
model.train()
optimizer.zero_grad()
model(**batch, labels=labels).loss.backward()
optimizer.step()
model.save_pretrained("run/adapter")
model.export_lora_gguf("run/writer.gguf")
```

The adapter adds `(alpha / rank) * B(A(dropout(x)))` on the original activation before the base's Hadamard rotation. B starts at zero. Alpha defaults to the rank and dropout defaults to zero. The optimizer updates only FP32 factors. TRL and Unsloth helpers use the training arguments' learning rate for LoRA. Embeddings and the Q4 draft layer are excluded. To train codes or scales, omit LoRA settings.

Resume with `BonsaiForCausalLM.from_pretrained("run/adapter", device="cuda")` and restore optimizer state separately. Use `model.eval()` and `with model.disable_adapter():` for reference inference. This changes module state temporarily, so avoid concurrent calls and finish backpropagation before switching.

The CLI detects LoRA checkpoints. Export writes a separate FP32 adapter GGUF. Keep the original model available. Verification checks the source hash and factors, and optional Prism checks run the original with the adapter attached.

```bash
bonsai-ptq diagnostics run/adapter
bonsai-ptq export run/adapter run/writer.gguf
bonsai-ptq verify run/adapter run/writer.gguf --prism ~/prism --torch-device cuda --mtp
~/prism/build/bin/llama-cli -m ~/LLM/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --lora run/writer.gguf
```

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

Both SFT helpers use projected AdamW and expect padded batches with the default NLL loss. They support both direct updates and native LoRA. Cached generation and sequence packing are unsupported. Standalone TRL uses Bonsai's loss, so fused-head entropy and token accuracy metrics are unavailable.

## Export the checkpoint

Keep the original GGUF available. Reloading checks its SHA-256.

```bash
bonsai-ptq diagnostics run/checkpoint
bonsai-ptq export run/checkpoint trained.gguf
bonsai-ptq verify run/checkpoint trained.gguf
```

The FP32 training weights can move for many steps before any ternary code flips. Use `diagnostics` to see how many codes and scales changed.

To reload the weights, use `BonsaiForCausalLM.from_pretrained("run/checkpoint", device="cuda")`. Pass `source="/new/path/model.gguf"` if you moved the original file. For a full training resume, also restore your optimizer, scheduler and data position.

Run `bonsai-ptq --help` for all commands, including Prism runtime verification and paired evaluation.

## Evaluate held-out tokens with Prism

Use `bonsai-ptq evaluate base.gguf writer.gguf heldout.jsonl --prism ~/prism --minimum-nll-gain 0` to compare a full model or adapter to its source. Provide one unpadded sequence per line. The probe scores next tokens in bounded chunks. The first position has no preceding prediction.

```json
{"input_ids":[10,11,12,13,14],"labels":[-100,-100,-100,13,14],"group":"story-7"}
```

Omit `labels` to score the whole sequence. To score a completion, copy the input IDs and replace ignored tokens with `-100`. Provide a common string or integer `group` for related examples so the confidence interval resamples them together. Ungrouped examples are independent.

## License

[BSD 3-Clause](LICENSE) © 2026 electroglyph
