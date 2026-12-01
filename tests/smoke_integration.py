"""Exercise default BF16 compute and a caller-defined TRL-style trainer on CUDA."""

import argparse
import gc
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import TrainingArguments, default_data_collator

from bonsai_trainer import BonsaiForCausalLM, install_projection, parameter_groups
from bonsai_trainer.training import normalize_token_gradients, target_count

NAME = "blk.0.ffn_down.weight"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sequence-length", type=int, default=128)
    args = p.parse_args()
    if args.sequence_length < 33:
        p.error("--sequence-length must be at least 33")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from trl import __version__ as trl_version
    from trl.trainer.base_trainer import _BaseTrainer

    torch.set_num_threads(4)
    torch.manual_seed(1)
    torch.cuda.reset_peak_memory_stats()
    model, tok = BonsaiForCausalLM.from_ptq1_gguf(args.source, device="cuda", trainable=[NAME])
    model.gradient_checkpointing_enable()
    matrix = model.selected[NAME]
    groups = parameter_groups(model)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.99), foreach=False)
    install_projection(optimizer, model)
    # These are synthetic smoke inputs to exercise chunked GDN backward and token accumulation.
    text = "During their trip, they explored the old city and took the train to the mountains. "
    long_ids = torch.tensor([tok.encode(text * args.sequence_length)[:args.sequence_length]], device="cuda")
    short_ids = long_ids[:, :33]
    start = time.monotonic()
    targets = 0
    losses = []
    for ids in (long_ids, short_ids):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(ids, labels=ids)
        count = target_count(ids).item()
        losses.append(result.loss.item())
        (result.loss * count).backward()
        targets += count
        del result
    assert normalize_token_gradients(model.parameters(), targets)
    assert matrix.shadows.dtype == matrix.scales.dtype == torch.float32
    unorm, dnorm = matrix.shadows.grad.norm().item(), matrix.scales.grad.norm().item()
    assert unorm > 0 and dnorm > 0
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True).item()
    started_scales = matrix.scales.detach().clone()
    optimizer.step()
    changed = ((started_scales.half() != matrix.scales.detach().half()).sum().item())
    assert changed > 0
    optimizer.zero_grad(set_to_none=True)

    # Actual non-fused GradScaler skips optimizer.step when unscaled gradients are nonfinite.
    param = torch.nn.Parameter(torch.tensor(0., device="cuda"))
    control = torch.optim.SGD([param], lr=1.)
    a = []
    control.register_step_post_hook(lambda *_: a.append(True))
    scaler = torch.amp.GradScaler("cuda")
    scaler.scale(param * float("inf")).backward()
    scaler.step(control)
    scaler.update()
    assert not a and param.item() == 0.
    report = {
        "gpu": torch.cuda.get_device_name(), "trl": trl_version, "precision": model.precision,
        "sequence_lengths": [args.sequence_length, 33], "targets": targets, "losses": losses, "gradient_norm": grad_norm,
        "shadow_gradient_norm": unorm, "scale_gradient_norm": dnorm,
        "rounded_scale_changes": changed, "absolute_scale_lr": groups[1]["lr"],
        "seconds": time.monotonic() - start, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "amp_skip_did_not_run_post_hook": True,
    }
    print(json.dumps(report, indent=2), flush=True)
    (args.output / "integration.json").write_text(json.dumps(report, indent=2) + "\n")
    del optimizer, groups, started_scales
    torch.cuda.empty_cache()

    class CallerTrainer(_BaseTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
            logits = outputs.logits[:, :-1]
            labels = inputs["labels"][:, 1:]
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            return (loss, outputs) if return_outputs else loss

    opt = torch.optim.SGD(parameter_groups(model, shadow_lr=0.001), lr=0.001)
    install_projection(opt, model)
    example = short_ids[0, :9].cpu()
    trainer = CallerTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output / "caller-trainer"), max_steps=1,
            per_device_train_batch_size=1, save_strategy="steps", save_steps=1, report_to=[],
            disable_tqdm=True, gradient_checkpointing=True, optim="adamw_torch",
        ),
        processing_class=tok, train_dataset=[{
            "input_ids": example, "attention_mask": torch.ones_like(example), "labels": example,
        }], data_collator=default_data_collator, optimizers=(opt, None),
    )
    result = trainer.train()
    assert result.global_step == 1 and result.training_loss > 0
    checkpoint = args.output / "caller-trainer" / "checkpoint-1"
    restored = BonsaiForCausalLM.from_pretrained(checkpoint)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value.cpu(), restored.state_dict()[name], atol=0, rtol=0)
    report["caller_trl_base_trainer"] = {"steps": result.global_step, "loss": result.training_loss,
                                         "masters_reloaded_bit_exact": True}
    report["passed"] = True
    (args.output / "integration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    del trainer, model, matrix
    gc.collect()


if __name__ == "__main__":
    main()
