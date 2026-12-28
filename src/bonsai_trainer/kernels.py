"""Streaming CUDA unpack. Each work item produces one stored weight."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant(src, dst, n: tl.constexpr, mult: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * tile + tl.arange(0, tile)
    col = i % (128 * mult)
    block = (i // (128 * mult)) * (26 * mult + 2)
    lanes: tl.constexpr = 16 * mult
    middle: tl.constexpr = 5 * lanes
    tail: tl.constexpr = middle + 5 * (lanes // 2)
    lane = tl.where(
        col < middle, col % lanes,
        tl.where(col < tail, lanes + col % (lanes // 2), 3 * lanes // 2 + col % (lanes // 8)),
    )
    plane = tl.where(
        col < middle, col // lanes,
        tl.where(col < tail, (col - middle) // (lanes // 2), (col - tail) // (lanes // 8)),
    )
    power = tl.where(plane == 0, 1, tl.where(plane == 1, 3,
                     tl.where(plane == 2, 9, tl.where(plane == 3, 27, 81))))
    payload = tl.load(src + block + lane, i < n, 0).to(tl.int32)
    trit = (((payload * power) & 255) * 3 // 256) - 1
    low = tl.load(src + block + 26 * mult, i < n, 0).to(tl.uint16)
    high = tl.load(src + block + 26 * mult + 1, i < n, 0).to(tl.uint16)
    scale = (low | (high << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    tl.store(dst + i, trit.to(tl.float32) * scale, i < n)


def dequant(blocks, dtype):
    rows, groups, size = blocks.shape
    if size not in (28, 54) or blocks.dtype != torch.uint8 or not blocks.is_contiguous():
        raise ValueError("Expected contiguous ternary blocks")
    mult = (size - 2) // 26
    result = torch.empty((rows, groups * 128 * mult), dtype=dtype, device=blocks.device)
    n = result.numel()
    if n:
        with torch.cuda.device(blocks.device):
            _dequant[(triton.cdiv(n, 512),)](blocks, result, n, mult, 512)
    return result
