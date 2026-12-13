"""Stored-basis projections, including a tiled backward with FP32 masters."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec import hard_codes, rounded_scales, unpack


def fwht(x, block_size=1024):
    """Block-diagonal orthonormal Sylvester transform on the last axis."""
    if block_size < 1 or block_size & (block_size - 1) or x.shape[-1] % block_size:
        raise ValueError("Invalid normalized Hadamard block size")
    y = x.float().reshape(-1, block_size)
    stride = 1
    while stride < block_size:
        a, b = y.reshape(y.shape[0], -1, 2, stride).unbind(-2)
        y = torch.stack((a + b, a - b), dim=-2).reshape(-1, block_size)
        stride *= 2
    return y.reshape(x.shape) * (block_size ** -0.5)


def hard_weight(shadows, scales, dtype):
    return (hard_codes(shadows) * rounded_scales(scales).float().unsqueeze(-1)).flatten(1).to(dtype)


def ste_lookup(shadows, scales):
    q = hard_codes(shadows).detach() + (shadows - shadows.detach())
    d = rounded_scales(scales).float().detach() + (scales - scales.detach())
    return (q * d.unsqueeze(-1)).flatten(1)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shadows, scales, matrix):
        ctx.matrix = matrix
        x_compute = x.to(matrix.compute_dtype)
        ctx.save_for_backward(x_compute if any(ctx.needs_input_grad[1:3]) else None, shadows, scales)
        result = torch.empty((x.shape[0], matrix.rows), dtype=torch.float32, device=x.device)
        for start, end in matrix.tiles():
            w = matrix.tile(start, end, x.device, shadows, scales)
            result[:, start:end] = F.linear(x_compute, w)
        return result

    @staticmethod
    def backward(ctx, grad_y):
        matrix = ctx.matrix
        x, shadows, scales = ctx.saved_tensors
        need_x, need_u, need_s, _ = ctx.needs_input_grad
        grad_x = grad_y.new_zeros((len(grad_y), matrix.width)) if need_x else None
        grad_u = torch.empty_like(shadows) if need_u else None
        grad_s = torch.empty_like(scales) if need_s else None
        with torch.autocast(grad_y.device.type, enabled=False):
            for start, end in matrix.tiles():
                dy = grad_y[:, start:end]
                if need_x:
                    w = matrix.tile(start, end, grad_y.device, shadows, scales)
                    grad_x.add_(dy.to(matrix.compute_dtype) @ w)
                if need_u or need_s:
                    g = (dy.to(matrix.compute_dtype).float().T @ x.float()).reshape(end - start, -1, 128)
                    if need_u:
                        grad_u[start:end] = g * rounded_scales(scales[start:end]).float().unsqueeze(-1)
                    if need_s:
                        grad_s[start:end] = (g * hard_codes(shadows[start:end])).sum(-1)
        return grad_x, grad_u, grad_s, None


class LoRA(nn.Module):
    """Low-rank residual in the original (pre-Hadamard) activation basis."""

    def __init__(self, width, rows, rank, alpha, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.a = nn.Linear(width, rank, bias=False, dtype=torch.float32)
        self.b = nn.Linear(rank, rows, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank
        self.enabled = True

    def effective_a(self, *, cpu=False):
        return self.a.weight.cpu() if cpu else self.a.weight

    def forward(self, x):
        return self.b(self.a(self.dropout(x.float()))) * self.scale


class PackedWeight(nn.Module):
    def __init__(self, source, tensor, signs, block_size, *, train_codes, train_scales,
                 compute_dtype, tile_rows, resident, embedding=False):
        super().__init__()
        self.source = source
        self.tensor = tensor
        self.rows, self.width = tensor.shape
        self.in_features = self.embedding_dim = self.width
        self.out_features = self.num_embeddings = self.rows
        self.block_size = block_size
        self.compute_dtype = compute_dtype
        self.tile_rows = tile_rows
        self.resident = resident
        self.embedding = embedding
        self.lora = None
        self.register_buffer("signs", signs, persistent=False)
        self.register_buffer("packed", None, persistent=False)
        self.register_parameter("shadows", None)
        self.register_parameter("scales", None)
        if train_codes or train_scales:
            shape = (self.rows, self.width // 128)
            self.shadows = nn.Parameter(torch.empty((*shape, 128), dtype=torch.float32), requires_grad=train_codes)
            self.scales = nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=train_scales)
            with torch.no_grad():
                for start, end in self.tiles():
                    trits, delta = unpack(self.source.blocks(tensor)[start:end])
                    self.shadows[start:end].copy_(torch.from_numpy(trits))
                    self.scales[start:end].copy_(torch.from_numpy(delta.astype(np.float32)))
                    if not np.all(np.isfinite(delta) & (delta >= 0)):
                        raise ValueError(f"Invalid scale in {tensor.name}")

    def tiles(self):
        for start in range(0, self.rows, self.tile_rows):
            yield start, min(start + self.tile_rows, self.rows)

    def rotate(self, x):
        return fwht(x.float() * self.signs, self.block_size)

    def _packed_slice(self, start, end, device):
        if self.resident and self.packed is None:
            self.packed = torch.from_numpy(self.source.blocks(self.tensor).copy()).to(device)
        if self.packed is not None:
            return self.packed[start:end]
        return torch.from_numpy(self.source.blocks(self.tensor)[start:end].copy()).to(device)

    def tile(self, start, end, device, shadows, scales):
        if shadows is not None:
            return hard_weight(shadows[start:end], scales[start:end], self.compute_dtype)
        if device.type == "cuda":
            try:
                from .kernels import dequant
            except ImportError:
                pass
            else:
                return dequant(self._packed_slice(start, end, device), self.compute_dtype)
        trits, delta = unpack(self.source.blocks(self.tensor)[start:end])
        stored = (trits * delta.astype(np.float32)[..., None]).reshape(end - start, self.width)
        return torch.from_numpy(stored).to(device=device, dtype=self.compute_dtype)

    def forward(self, x, *, rotated=False, original=None):
        if self.embedding:
            if self.shadows is None:
                trits, delta = unpack(self.source.blocks(self.tensor)[x.detach().cpu().numpy()])
                e = (trits * delta.astype(np.float32)[..., None]).reshape(*x.shape, self.width)
                e = torch.from_numpy(e).to(x.device)
            else:
                ids = x.reshape(-1)
                e = ste_lookup(self.shadows[ids], self.scales[ids]).reshape(*x.shape, self.width)
            return fwht(e, self.block_size) * self.signs
        hidden = x if rotated else self.rotate(x)
        with torch.autocast(hidden.device.type, enabled=False):
            y = _Projection.apply(hidden.reshape(-1, self.width), self.shadows, self.scales, self)
            y = y.reshape(*x.shape[:-1], self.rows)
            if self.lora is not None and self.lora.enabled:
                if rotated and original is None:
                    raise ValueError("LoRA needs the original input before rotation")
                y = y + self.lora(original if rotated else x)
        return y
