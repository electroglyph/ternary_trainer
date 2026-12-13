"""Null-Basis LoRA (Fang et al., arXiv:2609.25618), in unrotated input coordinates."""

from contextlib import ExitStack
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from .graph import rms


class NullBasisLoRA(nn.Module):
    """Train B and C only. N consists of the trailing columns of a fixed orthogonal Q."""

    def __init__(self, width, rows, rank, alpha, dropout, protected, representation):
        super().__init__()
        if not 0 < protected <= width - rank:
            raise ValueError("Insufficient null dimension for the requested rank")
        self.protected = protected
        self.scale = alpha / rank
        self.enabled = True
        self.dropout = nn.Dropout(dropout)
        self.c = nn.Linear(width - protected, rank, bias=False, dtype=torch.float32)
        self.b = nn.Linear(rank, rows, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.b.weight)
        if representation == "qr":
            # geqrf stores Q implicitly as Householder reflectors. Keep the exact
            # coordinates across resumes, even for degenerate eigenvalues.
            self.register_buffer("basis", torch.empty(width, protected, dtype=torch.float32))
            self.register_buffer("tau", torch.empty(protected, dtype=torch.float32))
        elif representation == "dense":
            self.register_buffer("basis", torch.empty(width, width - protected, dtype=torch.float32))
            self.register_buffer("tau", None)
        else:
            raise ValueError("Unknown NB-LoRA basis representation")

    def effective_a(self, *, cpu=False):
        # Fold on CPU for reproducible GGUF bytes across CPU and CUDA exports.
        c, basis, tau = self.c.weight, self.basis, self.tau
        if cpu:
            c, basis = c.cpu(), basis.cpu()
            if tau is not None:
                tau = tau.cpu()
        if tau is None:
            return c @ basis.T
        padded = F.pad(c.T, (0, 0, self.protected, 0))
        return torch.ormqr(basis, tau, padded).T

    def coordinates(self, x):
        """Project rows onto the fixed null basis, for held-out diagnostics."""
        if self.tau is None:
            return x @ self.basis
        return torch.ormqr(self.basis, self.tau, x.T, transpose=True).T[:, self.protected:]

    def forward(self, x):
        # Dropout before the projection would perturb protected directions.
        return self.b(self.dropout(F.linear(x.float(), self.effective_a()))) * self.scale


class _Moments:
    """Buffer short samples for thin SVD, otherwise stream one uncentered Gram."""

    def __init__(self, width):
        self.width = width
        self.rows = []
        self.count = 0
        self.gram = None

    def add(self, rows):
        rows = rows.detach().to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(rows).all():
            raise ValueError("Nonfinite calibration activations")
        self.count += len(rows)
        if self.gram is None and self.count <= min(self.width // 2, 1024):
            self.rows.append(rows)
            return
        if self.gram is None:
            self.gram = torch.zeros(self.width, self.width, dtype=torch.float32)
            if self.rows:
                prefix = torch.cat(self.rows)
                self.gram.addmm_(prefix.T, prefix)
                self.rows.clear()
        self.gram.addmm_(rows.T, rows)

    def solve(self, energy):
        if self.gram is not None and not torch.isfinite(self.gram).all():
            raise ValueError("Nonfinite activation Gram matrix")
        if self.gram is None:
            _, singular, vt = torch.linalg.svd(torch.cat(self.rows), full_matrices=False)
            values, vectors = singular.double().square(), vt.T
        else:
            # addmm(X.T, X) is symmetric. eigh reads only the lower triangle.
            values, vectors = torch.linalg.eigh(self.gram)
            values = values.double().clamp_min(0).flip(0)
        cumulative = values.cumsum(0)
        if not torch.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
            raise ValueError("Cannot calibrate on zero or nonfinite activation energy")
        cumulative = cumulative / cumulative[-1]
        p = int(torch.searchsorted(cumulative, energy)) + 1
        if self.gram is not None and p > self.width // 2:
            # eigh returns ascending eigenvalues.
            return p, cumulative[p - 1].item(), vectors[:, :self.width - p].contiguous(), None
        leading = vectors[:, :p] if self.gram is None else vectors[:, -p:]
        basis, tau = torch.geqrf(leading)
        return p, cumulative[p - 1].item(), basis.contiguous(), tau


def _adapter(model, name, info):
    m = model.selected[name]
    return NullBasisLoRA(m.width, m.rows, model.lora_rank, model.lora_alpha,
                         model.lora_dropout, info["protected"], info["representation"])


def _attach(model, adapters, config):
    for name, adapter in adapters.items():
        model.selected[name].lora = adapter.train(model.training)
    model.nb_lora = config
    model._ddp_params_and_buffers_to_ignore.update(name for name, _ in model.named_buffers())


def restore_nb_lora(model, config):
    """Create correctly shaped buffers immediately before strict checkpoint loading."""
    if not model.lora_rank or set(config["modules"]) != set(model.selected):
        raise ValueError("NB-LoRA checkpoint targets do not match the model")
    _attach(model, {n: _adapter(model, n, info) for n, info in config["modules"].items()}, config)


def _example(example, spec):
    ids = torch.as_tensor(example["input_ids"], device="cpu")
    if (ids.ndim != 1 or not 0 < ids.numel() <= spec.context
            or ids.dtype not in (torch.int32, torch.int64) or ids.min() < 0 or ids.max() >= spec.vocab):
        raise ValueError("Expected one unpadded sequence of valid input_ids")
    mask = torch.as_tensor(example["reasoning_mask"], device="cpu")
    if mask.shape != ids.shape or not ((mask == 0) | (mask == 1)).all() or not mask.any():
        raise ValueError("reasoning_mask must be binary, match input_ids and select at least one row")
    if "attention_mask" in example:
        attention = torch.as_tensor(example["attention_mask"])
        if attention.shape != ids.shape or not attention.eq(1).all():
            raise ValueError("Remove padding before calibration")
    return ids.long(), mask.bool()


def _capture_inputs(model, examples, consume):
    device = model.final_norm.device
    digest = sha256()
    count = tokens = 0

    def capture(layer, args, kwargs):
        # Shared rotations pass the original residual separately. Down projections
        # instead receive the post-gating product directly.
        x = kwargs["original"] if kwargs.get("rotated") else args[0]
        consume(layer.tensor.name, x[mask])

    with ExitStack() as stack:
        stack.callback(model.train, model.training)
        model.eval()
        stack.enter_context(model.disable_adapter())
        stack.enter_context(torch.autocast(device.type, enabled=False))
        for layer in model.selected.values():
            handle = layer.register_forward_pre_hook(capture, with_kwargs=True)
            stack.callback(handle.remove)
        for example in examples:
            ids, mask = _example(example, model.spec)
            count += 1
            tokens += int(mask.sum())
            digest.update(len(ids).to_bytes(8, "little"))
            digest.update(ids.numpy().tobytes())
            digest.update(mask.numpy().tobytes())
            ids, mask = ids.to(device), mask.to(device)
            hidden = model._backbone(ids, torch.arange(len(ids), device=device))
            if model.lm_head.tensor.name in model.selected:
                consume(model.lm_head.tensor.name, rms(hidden, model.final_norm, model.spec.eps)[mask])
    if not count:
        raise ValueError("No calibration examples")
    return {"examples": count, "tokens": tokens, "anchors_sha256": digest.hexdigest()}


@torch.no_grad()
def nb_lora_residual_energy(model, examples):
    """Return each layer's ||H N||² / ||H||² with the adapter disabled."""
    if model.nb_lora is None:
        raise ValueError("Expected a calibrated NB-LoRA model")
    sums = {name: torch.zeros(2, dtype=torch.float64, device=m.lora.basis.device)
            for name, m in model.selected.items()}

    def measure(name, x):
        z = model.selected[name].lora.coordinates(x)
        sums[name][0] += z.square().sum(dtype=torch.float64)
        sums[name][1] += x.square().sum(dtype=torch.float64)

    _capture_inputs(model, examples, measure)
    report = {}
    for name, pair in sums.items():
        if not torch.isfinite(pair).all() or pair[1] <= 0:
            raise ValueError(f"Invalid activation energy for {name}")
        report[name] = (pair[0] / pair[1]).item()
    return report


# Inference tensors cannot participate in a later training graph. An outer
# inference_mode is common when generating the calibration traces.
@torch.inference_mode(False)
@torch.no_grad()
def calibrate_nb_lora(model, examples, *, energy=0.99):
    """Convert fresh LoRA projections in place, before constructing the optimizer.

    Each example contains flat input_ids and an aligned binary reasoning_mask.
    Selected positions are input activations, with no causal label shift.
    """
    if not 0 < energy < 1:
        raise ValueError("Protected energy must lie strictly between 0 and 1")
    if not model.lora_rank or model.nb_lora is not None:
        raise ValueError("Calibrate a fresh LoRA model exactly once")
    if any(not m.lora.enabled or m.lora.b.weight.count_nonzero() for m in model.selected.values()):
        raise ValueError("Calibration requires fresh, enabled LoRA adapters with zero B")
    device = model.final_norm.device
    moments = {name: _Moments(m.width) for name, m in model.selected.items()}
    config = _capture_inputs(model, examples, lambda name, rows: moments[name].add(rows))
    config.update(energy=float(energy), modules={})
    adapters = {}
    for name in model.selected:
        stats = moments.pop(name)
        if stats.count != config["tokens"]:
            raise RuntimeError(f"Incomplete calibration capture for {name}")
        p, actual, basis, tau = stats.solve(energy)
        if stats.width - p < model.lora_rank:
            raise ValueError(f"{name} has only {stats.width - p} null dimensions, reduce lora_rank")
        info = {"protected": p, "null_dim": stats.width - p, "protected_energy": actual,
                "representation": "qr" if tau is not None else "dense"}
        adapter = _adapter(model, name, info)
        adapter.basis.copy_(basis)
        if tau is not None:
            adapter.tau.copy_(tau)
        adapters[name] = adapter.to(device)
        config["modules"][name] = info
        del stats
    _attach(model, adapters, config)
    return config
