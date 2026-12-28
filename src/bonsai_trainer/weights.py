"""Stored-basis projections, including a tiled backward with FP32 masters."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .gguf import TQ1_0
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
                    g = (dy.to(matrix.compute_dtype).float().T @ x.float()).reshape(end - start, -1, matrix.group_size)
                    if need_u:
                        grad_u[start:end] = g * rounded_scales(scales[start:end]).float().unsqueeze(-1)
                    if need_s:
                        grad_s[start:end] = (g * hard_codes(shadows[start:end])).sum(-1)
        return grad_x, grad_u, grad_s, None


class PackedWeight(nn.Module):
    def __init__(self, source, tensor, signs, block_size, *, train_codes, train_scales,
                 compute_dtype, tile_rows, resident, embedding=False):
        super().__init__()
        self.source = source
        self.tensor = tensor
        self.group_size = 256 if tensor.kind == TQ1_0 else 128
        self.post_signs = source.meta["prism.hadamard.sign_mode"] == "explicit-post"
        self.rows, self.width = tensor.shape
        self.in_features = self.embedding_dim = self.width
        self.out_features = self.num_embeddings = self.rows
        self.block_size = block_size
        self.compute_dtype = compute_dtype
        self.tile_rows = tile_rows
        self.resident = resident
        self.embedding = embedding
        self.register_buffer("signs", signs, persistent=False)
        self.register_buffer("packed", None, persistent=False)
        self.register_parameter("shadows", None)
        self.register_parameter("scales", None)
        if train_codes or train_scales:
            shape = (self.rows, self.width // self.group_size)
            self.shadows = nn.Parameter(torch.empty((*shape, self.group_size), dtype=torch.float32), requires_grad=train_codes)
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
        if self.post_signs:
            return fwht(x, self.block_size) * self.signs
        return fwht(x.float() * self.signs, self.block_size)

    def _packed_slice(self, start, end, device):
        if self.resident and self.packed is None:
            self.packed = torch.from_numpy(self.source.blocks(self.tensor).copy()).to(device)
        if self.packed is not None:
            return self.packed[start:end]
        return torch.from_numpy(self.source.blocks(self.tensor)[start:end].copy()).to(device)

    def tile(self, start, end, device, shadows, scales, *, dtype=None):
        dtype = dtype or self.compute_dtype
        if shadows is not None:
            return hard_weight(shadows[start:end], scales[start:end], dtype)
        if device.type == "cuda":
            try:
                from .kernels import dequant
            except ImportError:
                pass
            else:
                return dequant(self._packed_slice(start, end, device), dtype)
        blocks = self.source.blocks(self.tensor)[start:end] if self.packed is None else self.packed[start:end].cpu().numpy()
        trits, delta = unpack(blocks)
        stored = (trits * delta.astype(np.float32)[..., None]).reshape(end - start, self.width)
        return torch.from_numpy(stored).to(device=device, dtype=dtype)

    def forward(self, x, *, rotated=False):
        if self.embedding:
            if self.shadows is None:
                trits, delta = unpack(self.source.blocks(self.tensor)[x.detach().cpu().numpy()])
                e = (trits * delta.astype(np.float32)[..., None]).reshape(*x.shape, self.width)
                e = torch.from_numpy(e).to(x.device)
            else:
                ids = x.reshape(-1)
                e = ste_lookup(self.shadows[ids], self.scales[ids]).reshape(*x.shape, self.width)
            if self.post_signs:
                return fwht(e * self.signs, self.block_size)
            return fwht(e, self.block_size) * self.signs
        hidden = x if rotated else self.rotate(x)
        with torch.autocast(hidden.device.type, enabled=False):
            y = _Projection.apply(hidden.reshape(-1, self.width), self.shadows, self.scales, self)
        return y.reshape(*x.shape[:-1], self.rows)


class FrozenKWeight(nn.Module):
    """Unrotated K-quant vocabulary tables. Decode only requested embedding rows."""

    def __init__(self, source, tensor, dtype, tile_rows, resident):
        super().__init__()
        self.source, self.tensor = source, tensor
        self.rows, self.width = tensor.shape
        self.in_features = self.embedding_dim = self.width
        self.out_features = self.num_embeddings = self.rows
        self.compute_dtype, self.tile_rows = dtype, tile_rows
        self.cache_head = resident
        self.register_buffer("dense", None, persistent=False)

    def decode(self, rows):
        from gguf import GGMLQuantizationType, dequantize

        blocks = self.source.blocks(self.tensor)[rows]
        return torch.from_numpy(dequantize(blocks.reshape(len(blocks), -1),
                                           GGMLQuantizationType(self.tensor.kind)))

    def forward(self, x, *, rotated=False):
        if rotated:
            raise ValueError("K-quant vocabulary tables are unrotated")
        if self.tensor.name == "token_embd.weight":
            ids = x.reshape(-1).cpu().numpy()
            if not ids.size:
                return torch.empty((*x.shape, self.width), device=x.device, dtype=torch.float32)
            return self.decode(ids).to(x.device).reshape(*x.shape, self.width)
        with torch.autocast(x.device.type, enabled=False):
            x = x.to(self.compute_dtype)
            if self.cache_head and self.dense is None:
                with torch.inference_mode(False):
                    weight = x.new_empty(self.rows, self.width)
                    for i in range(0, self.rows, self.tile_rows):
                        rows = slice(i, i + self.tile_rows)
                        weight[rows].copy_(self.decode(rows))
                    self.dense = weight
            if self.dense is not None:
                return F.linear(x, self.dense).float()
            return torch.cat([
                F.linear(x, self.decode(slice(i, i + self.tile_rows)).to(x)).float()
                for i in range(0, self.rows, self.tile_rows)
            ], dim=-1)
