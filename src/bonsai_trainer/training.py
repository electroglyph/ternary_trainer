"""Optimizer groups and update accounting for caller-owned training loops."""

import math

import numpy as np
import torch


def source_scale_median(source, name):
    tensor = source.tensors.get(name)
    if tensor is None:
        raise ValueError(f"Unknown tensor {name}")
    delta = source.blocks(tensor)[..., 26:28].view("<f2")[..., 0]
    if not np.all(np.isfinite(delta) & (delta >= 0)):
        raise ValueError(f"Invalid source scale in {name}")
    positive = delta[delta > 0]
    if not positive.size:
        return 0.
    middle = (positive.size - 1) // 2
    return float(np.partition(positive, middle)[middle])


def parameter_groups(model, *, shadow_lr=0.003, scale_relative_lr=0.001, lora_lr=5e-5):
    if any(not math.isfinite(lr) or lr < 0 for lr in (shadow_lr, scale_relative_lr, lora_lr)):
        raise ValueError("Learning rates must be finite and nonnegative")
    groups = []
    for name, matrix in model.selected.items():
        if matrix.lora is not None:
            groups.append({"params": list(matrix.lora.parameters()), "lr": lora_lr, "weight_decay": 0.,
                           "gguf_name": name, "master": "lora"})
            continue
        if matrix.shadows.requires_grad:
            groups.append({"params": [matrix.shadows], "lr": shadow_lr, "weight_decay": 0.,
                           "gguf_name": name, "master": "trits"})
        if matrix.scales.requires_grad:
            lr = scale_relative_lr * source_scale_median(model.source, name)
            groups.append({"params": [matrix.scales], "lr": lr, "weight_decay": 0.,
                           "gguf_name": name, "master": "scales"})
    return groups


def install_projection(optimizer, model, *, clamp_shadows=True):
    """Install on the underlying optimizer before a caller wraps it in AMP."""
    if getattr(optimizer, "fused", False) or any(group.get("fused") for group in optimizer.param_groups):
        raise ValueError("Use a non-fused optimizer so AMP skips suppress post-step projection")
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}

    adapters = [(matrix, matrix.lora) for matrix in model.selected.values() if matrix.lora is not None]
    bounds = []
    for name, matrix in model.selected.items():
        if matrix.lora is not None:
            bounds.extend((name, p, None) for p in matrix.lora.parameters() if id(p) in owned)
        if id(matrix.shadows) in owned:
            bounds.append((name, matrix.shadows, (-1, 1) if clamp_shadows else None))
        if id(matrix.scales) in owned:
            bounds.append((name, matrix.scales, (0, 65504)))

    @torch.no_grad()
    def project(_optimizer, _args, _kwargs):
        if any(matrix.lora is not original for matrix, original in adapters):
            raise RuntimeError("Adapter parameters changed. Rebuild the optimizer after NB-LoRA calibration.")
        active = [(name, p, clip) for name, p, clip in bounds if p.grad is not None]
        for name, p, _ in active:
            if not torch.isfinite(p).all().item():
                raise FloatingPointError(f"Nonfinite master after optimizer update in {name}")
        for _, p, clip in active:
            if clip is not None:
                p.clamp_(*clip)

    return optimizer.register_step_post_hook(project)


def projected_adamw(model, *, shadow_lr=0.003, scale_relative_lr=0.001, lora_lr=5e-5, betas=(0.9, 0.99), eps=1e-8):
    """Build AdamW with separate master learning rates and post-step projection."""
    groups = parameter_groups(model, shadow_lr=shadow_lr, scale_relative_lr=scale_relative_lr, lora_lr=lora_lr)
    if not groups:
        raise ValueError("Select at least one trainable GGUF tensor")
    optimizer = torch.optim.AdamW(groups, betas=betas, eps=eps, foreach=False, fused=False)
    install_projection(optimizer, model)
    return optimizer


class CausalLabelCollator:
    """Mask unpredicted positions before Trainer counts targets across microbatches."""

    def __init__(self, collator):
        self.collator = collator

    def __call__(self, examples):
        batch = self.collator(examples)
        if "labels" in batch:
            labels = batch["labels"].clone()
            labels[:, 0] = -100
            if "attention_mask" in batch:
                mask = batch["attention_mask"].bool()
                labels[:, 1:].masked_fill_(~(mask[:, 1:] & mask[:, :-1]), -100)
            batch["labels"] = labels
        return batch


def make_unsloth_trainer(model, tokenizer, *, args, train_dataset, optimizer=None, **kwargs):
    """Build UnslothTrainer for an already loaded PTQ1_0 model. Import unsloth first."""
    from unsloth import UnslothTrainer

    return _sft_trainer(UnslothTrainer, model, tokenizer, args, train_dataset, optimizer, kwargs)


def make_sft_trainer(model, tokenizer, *, args, train_dataset, optimizer=None, **kwargs):
    """Use TRL dataset preparation with Bonsai's packed causal loss."""
    from transformers import Trainer
    from trl import SFTTrainer

    class BonsaiSFTTrainer(SFTTrainer):
        # TRL's fused loss reads lm_head.weight directly, bypassing PackedWeight.
        compute_loss = Trainer.compute_loss

    return _sft_trainer(BonsaiSFTTrainer, model, tokenizer, args, train_dataset, optimizer, kwargs)


def _sft_trainer(trainer_cls, model, tokenizer, args, train_dataset, optimizer, kwargs):
    if args.packing or args.padding_free or args.eval_packing:
        raise ValueError("Bonsai requires packing=False and padding_free=False")
    if args.loss_type != "nll":
        raise ValueError("Use loss_type='nll' with the packed Bonsai LM head")
    if "optimizers" in kwargs or "optimizer_cls_and_kwargs" in kwargs:
        raise ValueError("Pass a projected optimizer via optimizer= instead")
    args.padding_free = False
    if optimizer is None:
        optimizer = projected_adamw(model, shadow_lr=args.learning_rate, lora_lr=args.learning_rate)
    trainer = trainer_cls(
        model=model, processing_class=tokenizer, args=args, train_dataset=train_dataset, **kwargs
    )
    # Some generated Unsloth trainers discard the optimizers constructor argument.
    trainer.data_collator = CausalLabelCollator(trainer.data_collator)
    trainer.optimizer = optimizer
    return trainer


def target_count(labels, mask=None):
    valid = labels[:, 1:].ne(-100)
    if mask is not None:
        valid = valid & mask[:, 1:].bool() & mask[:, :-1].bool()
    return valid.sum()


@torch.no_grad()
def normalize_token_gradients(parameters, total_targets, *, ddp_world_size=1):
    """Apply after AMP unscale. Return False for an empty accumulation window."""
    if total_targets < 0 or ddp_world_size < 1:
        raise ValueError("Invalid target count or world size")
    if total_targets == 0:
        return False
    factor = ddp_world_size / total_targets
    for p in parameters:
        if p.grad is not None:
            p.grad.mul_(factor)
    return True


@torch.no_grad()
def diagnostics(model, previous=None):
    """Measure exact counts and sampled displacement quantiles on the stored basis."""
    from .codec import hard_tile, unpack

    if previous is not None and (previous.source.digest() != model.source.digest()
                                 or previous.lora_rank != model.lora_rank
                                 or previous.trainable_names != model.trainable_names):
        raise ValueError("Diagnostics require the same source and trainable names")
    report = {}
    for name, m in model.selected.items():
        if m.lora is not None:
            a, b = m.lora.effective_a(), m.lora.b.weight
            # ||BA||_F from rank-sized Gram matrices, without materializing BA.
            squared = ((b.T @ b) * (a @ a.T)).sum().clamp_min(0)
            report[name] = {"rank": model.lora_rank, "alpha": model.lora_alpha,
                            "delta_norm": squared.sqrt().item() * m.lora.scale}
            if model.nb_lora is not None:
                report[name].update(model.nb_lora["modules"][name])
            continue
        history = np.zeros(3, dtype=np.int64)
        flips = changed = near = newly_zero = dead = flips_since_previous = 0
        movements, relative_scales = [], []
        stride = max(1, m.width * m.rows // 65536)
        for start, end in m.tiles():
            old_q, old_d = unpack(model.source.blocks(m.tensor)[start:end])
            u, d = m.shadows[start:end], m.scales[start:end]
            new_q, new_d = hard_tile(u, d)
            history += np.bincount(new_q.ravel() + 1, minlength=3)
            flips += int(np.count_nonzero(old_q != new_q))
            changed += int(np.count_nonzero(old_d.view(np.uint16) != new_d.view(np.uint16)))
            near += ((u.abs() - 0.5).abs() <= 0.025).sum().item()
            newly_zero += int(np.count_nonzero((old_d > 0) & (new_d == 0)))
            dead += int(np.count_nonzero((new_d == 0) & (new_q == 0).all(-1)))
            if previous is None:
                ref = old_q.ravel()[::stride]
            else:
                last = previous.selected[name]
                last_u, last_d = last.shadows[start:end], last.scales[start:end]
                previous_q, _ = hard_tile(last_u, last_d)
                flips_since_previous += int(np.count_nonzero(previous_q != new_q))
                ref = last_u.flatten()[::stride].cpu().numpy()
            movements.append(np.abs(u.flatten()[::stride].cpu().numpy() - ref))
            group_stride = max(1, stride // 128)
            src = old_d.ravel()[::group_stride].astype(np.float32)
            now = new_d.ravel()[::group_stride].astype(np.float32)
            positive = src > 0
            relative_scales.append(np.abs(now[positive] - src[positive]) / src[positive])
        relative_scales = np.concatenate(relative_scales)
        report[name] = {
            "codes_minus_zero_plus": history.tolist(), "trit_flips": flips, "changed_scales": changed,
            "near_boundary_fraction": near / m.shadows.numel(),
            "newly_zero_scales": newly_zero, "zero_scale_all_zero_groups": dead,
            "sampled_shadow_motion_p50_p99": np.quantile(np.concatenate(movements), [0.5, 0.99]).tolist(),
            "sampled_relative_scale_change_p50_p99": (
                np.quantile(relative_scales, [0.5, 0.99]).tolist() if relative_scales.size else None
            ),
        }
        if previous is not None:
            report[name]["trit_flips_since_previous"] = flips_since_previous
    return report
