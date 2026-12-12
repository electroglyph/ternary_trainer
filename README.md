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

## Train for 10 steps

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

```python
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments
from bonsai_trainer import BonsaiForCausalLM, projected_adamw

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
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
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

Both SFT helpers use projected AdamW and expect padded batches with the default NLL loss. They train the selected GGUF weights directly. LoRA, cached generation and sequence packing are unsupported. Standalone TRL uses Bonsai's loss, so fused-head entropy and token accuracy metrics are unavailable.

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

## License

[BSD 3-Clause](LICENSE) © 2026 electroglyph
