"""Prism dense trit codec and the forward/export rounding rules."""

import numpy as np
import torch


def unpack(blocks):
    blocks = np.asarray(blocks)
    if blocks.dtype != np.uint8 or blocks.shape[-1:] not in ((28,), (54,)):
        raise ValueError("Ternary blocks must end in 28 or 54 uint8 bytes")
    n = (blocks.shape[-1] - 2) // 26
    payload = blocks[..., :-2].astype(np.uint16)

    def planes(lanes, count):
        factors = 3 ** np.arange(count, dtype=np.uint16)
        digits = ((lanes[..., None, :] * factors[:, None]) & 255) * 3 // 256
        return digits.astype(np.int8).reshape(*lanes.shape[:-1], count * lanes.shape[-1]) - 1

    trits = np.concatenate(
        (planes(payload[..., :16*n], 5), planes(payload[..., 16*n:24*n], 5),
         planes(payload[..., 24*n:], 4)), axis=-1,
    )
    scales = np.ascontiguousarray(blocks[..., -2:]).view("<f2")[..., 0]
    return trits, scales


def pack(trits, scales):
    trits = np.asarray(trits)
    scales = np.asarray(scales)
    if trits.shape[-1:] not in ((128,), (256,)) or trits.shape[:-1] != scales.shape or scales.dtype != np.dtype("<f2"):
        raise ValueError("Expected 128 or 256 trits per binary16 scale")
    if not np.issubdtype(trits.dtype, np.integer) or np.any((trits < -1) | (trits > 1)):
        raise ValueError("Trits must be integers in [-1, 1]")
    n = trits.shape[-1] // 128
    digits = trits.astype(np.uint16) + 1

    def lanes(values, width, count):
        factors = 3 ** np.arange(count - 1, -1, -1, dtype=np.uint16)
        accum = (values.reshape(*trits.shape[:-1], count, width) * factors[:, None]).sum(-2)
        return ((accum * (3 if count == 4 else 1) * 256 + 242) // 243).astype(np.uint8)

    scale_bytes = np.ascontiguousarray(scales[..., None]).view(np.uint8)
    return np.concatenate(
        (lanes(digits[..., :80*n], 16*n, 5), lanes(digits[..., 80*n:120*n], 8*n, 5),
         lanes(digits[..., 120*n:], 2*n, 4), scale_bytes), axis=-1,
    )


def hard_codes(shadows):
    return shadows.round().clamp(-1, 1)


def rounded_scales(scales):
    return scales.to(torch.float16)


def hard_tile(shadows, scales):
    """Return the exact integer values and binary16 bits that will be exported."""
    d = rounded_scales(scales)
    if not (torch.isfinite(shadows).all() & torch.isfinite(d).all() & (scales >= 0).all()).item():
        raise ValueError("Nonfinite shadows or scales outside the nonnegative FP16 range")
    return hard_codes(shadows).to(torch.int8).cpu().numpy(), d.cpu().numpy()
