"""Deletion tuning of stored PTQ1_0 gate coefficients (Lu et al., 2611.10866)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .weights import PackedWeight


class DeletionGate(PackedWeight):
    """Freeze the packed source. Only mask logits participate in optimization."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.shadows is not None or not self.tensor.name.endswith(".ffn_gate.weight"):
            raise ValueError("Deletion tuning requires frozen FFN gates")
        self.logits = nn.Parameter(torch.full((self.rows, self.width), 0.03, dtype=torch.float32))
        self.alpha = 100.0

    def base(self, start, end):
        return self.tile(start, end, self.logits.device, None, None, dtype=torch.float32)

    def soft_weight(self, start, end):
        return self.base(start, end) * torch.sigmoid(self.alpha * self.logits[start:end])

    def forward(self, x, *, rotated=False):
        hidden = x if rotated else self.rotate(x)
        with torch.autocast(hidden.device.type, enabled=False):
            hidden = hidden.to(self.compute_dtype)
            output = []
            for start, end in self.tiles():
                if self.training:
                    weight = self.soft_weight(start, end)
                else:
                    weight = self.base(start, end) * (self.logits[start:end] > 0)
                output.append(F.linear(hidden, weight.to(self.compute_dtype)).float())
            return torch.cat(output, dim=-1)

    @torch.no_grad()
    def initialize(self, norms, eta):
        # Exclude existing zeros. topk also handles ties at the quantile boundary.
        scores = self.base(0, self.rows).abs_()
        eligible = scores.ne(0)
        count = round(eta * eligible.sum().item())
        scores.mul_(norms).masked_fill_(~eligible, torch.inf)
        low = scores.flatten().topk(count, largest=False, sorted=False).indices
        self.logits.normal_(0.03, 0.01)
        self.logits.view(-1)[low] -= 0.06


@torch.no_grad()
def calibrate(model, prompts, eta=1 / 2048):
    """Collect channel norms on unmasked, rotated gate inputs without padding."""
    if not model.deletion or not 0 <= eta < 1:
        raise ValueError("Expected a deletion model and 0 <= eta < 1")
    gates = list(model.deletion_gates.values())
    norms = {g: g.logits.new_zeros(g.width) for g in gates}

    def observe(gate, args, kwargs):
        x = args[0] if kwargs.get("rotated") else gate.rotate(args[0])
        norms[gate].add_(x.float().reshape(-1, gate.width).square().sum(0))

    last = max(int(name.split(".")[1]) for name in model.deletion_gates)
    handles = [g.register_forward_pre_hook(observe, with_kwargs=True) for g in gates]
    try:
        # All positive logits in eval mode give the exact base projection.
        for g in gates:
            if not (g.logits > 0).all():
                raise ValueError("Calibrate a fresh deletion model only")
        training = model.training
        model.eval()
        try:
            for ids in prompts:
                model.last_token_residuals(ids, [last])
        finally:
            model.train(training)
    finally:
        for handle in handles:
            handle.remove()
    for norm in norms.values():
        if not torch.isfinite(norm).all() or not norm.any():
            raise ValueError("Missing or nonfinite calibration activations")
    for g, norm in norms.items():
        g.initialize(norm.sqrt(), eta)


def retention_backward(model, strength):
    """Add the gradient of -lambda ||masked W||² once per optimizer step."""
    if not model.deletion or not model.training or not 0 <= strength < math.inf:
        raise ValueError("Expected a deletion training model and nonnegative strength")
    if strength:
        for gate in model.deletion_gates.values():
            for start, end in gate.tiles():
                (-strength * gate.soft_weight(start, end).square().sum()).backward()
