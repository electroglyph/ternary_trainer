"""Streaming CUDA unpack. Each work item produces one stored weight."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant(src, dst, n: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    col = i % 128
    block = (i // 128) * 28
    lane = tl.where(col < 80, col % 16,
                    tl.where(col < 120, 16 + (col - 80) % 8, 24 + (col - 120) % 2))
    plane = tl.where(col < 80, col // 16,
                     tl.where(col < 120, (col - 80) // 8, (col - 120) // 2))
    power = tl.where(plane == 0, 1, tl.where(plane == 1, 3,
                     tl.where(plane == 2, 9, tl.where(plane == 3, 27, 81))))
    payload = tl.load(src + block + lane, i < n, 0).to(tl.int32)
    trit = (((payload * power) & 255) * 3 // 256) - 1
    low = tl.load(src + block + 26, i < n, 0).to(tl.uint16)
    high = tl.load(src + block + 27, i < n, 0).to(tl.uint16)
    scale = (low | (high << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    tl.store(dst + i, trit.to(tl.float32) * scale, i < n)


def dequant(blocks, dtype):
    rows, groups, _ = blocks.shape
    result = torch.empty((rows, groups * 128), dtype=dtype, device=blocks.device)
    n = result.numel()
    if n:
        with torch.cuda.device(blocks.device):
            _dequant[(triton.cdiv(n, 512),)](blocks, result, n, 512)
    return result
