"""Model checkpoints, transactional GGUF export and streaming verification."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .codec import hard_tile, pack, unpack
from .gguf import GGUF

_VERSION = 1
_CHUNK = 16 << 20


def _atomically_write(path, write):
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        result = write(temp)
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, path)
        return result
    finally:
        temp.unlink(missing_ok=True)


def checkpoint_metadata(model):
    return {
        "version": _VERSION,
        **({"nb_lora": model.nb_lora} if model.nb_lora is not None else {}),
        "source": str(model.source.path),
        "sha256": model.source.digest(),
        "trainable": list(model.trainable_names),
        "lora_rank": model.lora_rank,
        "lora_alpha": model.lora_alpha,
        "lora_dropout": model.lora_dropout,
        "train_codes": model.train_codes,
        "train_scales": model.train_scales,
        "precision": model.precision,
        "tile_rows": model.tile_rows,
        "resident": model.resident,
        "scan_chunk": model.spec.scan_chunk,
    }


def _validate_state(model, state):
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError("Expected a complete FP32 master state")
    for name, value in state.items():
        if value.dtype != torch.float32 or value.shape != expected[name].shape:
            raise ValueError(f"Expected FP32 tensor {name} with shape {tuple(expected[name].shape)}")
        # Validate large CPU masters in chunks without allocating a full-size mask.
        for chunk in value.split(max(1, (1 << 22) // value[0].numel())):
            if not torch.isfinite(chunk).all():
                raise ValueError(f"Nonfinite checkpoint tensor {name}")


def save_checkpoint(model, directory, state_dict=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = model.state_dict() if state_dict is None else state_dict
    tensors = {name: value.detach().to(device="cpu", copy=True).contiguous() for name, value in state.items()}
    _validate_state(model, tensors)
    metadata = checkpoint_metadata(model)
    model.config.save_pretrained(directory)
    _atomically_write(directory / "model.safetensors", lambda p: save_file(
        tensors, p, metadata={"format": "pt", "bonsai": json.dumps(metadata)},
    ))


def load_checkpoint(cls, directory, *, source=None, device=None, **overrides):
    from safetensors import safe_open

    weight_path = directory / "model.safetensors"
    with safe_open(weight_path, framework="pt") as handle:
        metadata = json.loads(handle.metadata()["bonsai"])
        version = metadata.pop("version")
        original = metadata.pop("source")
        path = GGUF(source if source is not None else original)
        digest = metadata.pop("sha256")
        if version != _VERSION:
            raise ValueError(f"Unsupported graph state version {version}")
        allowed = {"precision", "resident", "scan_chunk", "tile_rows"}
        if set(overrides) - allowed:
            raise TypeError(f"Unsupported checkpoint overrides: {set(overrides) - allowed}")
        if path.digest() != digest:
            raise ValueError("Checkpoint GGUF source SHA-256 mismatch")
        nb_config = metadata.pop("nb_lora", None)
        model = cls(path, **(metadata | overrides))
        if nb_config is not None:
            from .nb_lora import restore_nb_lora
            restore_nb_lora(model, nb_config)
        state = {name: handle.get_tensor(name) for name in handle.keys()}
    _validate_state(model, state)
    model.load_state_dict(state, strict=True)
    return model if device is None else model.to(device)


def _spans(model):
    return sorted((m.tensor.offset, m.tensor.offset + m.tensor.nbytes) for m in model.selected.values())


def _check_immutable(source, candidate, spans):
    start = 0
    for lo, hi in [*spans, (len(source.data), len(source.data))]:
        for i in range(start, lo, _CHUNK):
            end = min(lo, i + _CHUNK)
            if source.data[i:end] != candidate.data[i:end]:
                raise ValueError(f"Immutable bytes differ in [{i}, {end})")
        start = hi


@torch.no_grad()
def verify(model, path):
    """Check the complete file against a quiescent checkpoint or model."""
    if model.lora_rank:
        return verify_lora(model, path)
    source = model.source
    candidate = GGUF(path)
    try:
        if len(candidate.data) != len(source.data) or candidate.tensors != source.tensors:
            raise ValueError("GGUF file length or tensor descriptors changed")
        _check_immutable(source, candidate, _spans(model))
        changes = {}
        for name, m in model.selected.items():
            flips, scales_changed = 0, 0
            old_blocks = source.blocks(m.tensor)
            new_blocks = candidate.blocks(m.tensor)
            for start, end in m.tiles():
                actual_codes, actual_scales = unpack(new_blocks[start:end])
                expected_codes, expected_scales = hard_tile(m.shadows[start:end], m.scales[start:end])
                if not np.array_equal(actual_codes, expected_codes):
                    raise ValueError(f"{name} rows {start}:{end} export trits differ from checkpoint")
                if not np.array_equal(actual_scales.view(np.uint16), expected_scales.view(np.uint16)):
                    raise ValueError(f"{name} rows {start}:{end} export scale bits differ from checkpoint")
                old_codes, old_scales = unpack(old_blocks[start:end])
                flips += int(np.count_nonzero(actual_codes != old_codes))
                scales_changed += int(np.count_nonzero(actual_scales.view(np.uint16) != old_scales.view(np.uint16)))
                expected_bytes = _patch_blocks(old_blocks[start:end], old_codes,
                                               expected_codes, expected_scales)
                if not np.array_equal(new_blocks[start:end], expected_bytes):
                    raise ValueError(f"{name} rows {start}:{end} contain unexpected packed bytes")
            del old_blocks, new_blocks
            changes[name] = {"trit_flips": flips, "changed_scales": scales_changed}
        return {
            "source_sha256": source.digest(), "gguf_sha256": candidate.digest(),
            "tensors": len(source.tensors), "bytes": len(source.data), "changes": changes,
        }
    finally:
        # NumPy views into the mapping can still be alive while an exception propagates.
        del candidate


def _patch_blocks(original, old_codes, codes, scales):
    packed = pack(codes, scales)
    same_trits = (codes == old_codes).all(-1)
    packed[..., :26][same_trits] = original[..., :26][same_trits]
    return packed


@torch.no_grad()
def export(model, destination, *, validate=None):
    """Call between optimizer steps while no thread is mutating the masters."""
    if model.lora_rank:
        raise ValueError("Use export_lora_gguf for a separate LoRA adapter")
    destination = Path(destination)
    if (destination.resolve() == model.source.path
            or (destination.exists() and destination.samefile(model.source.path))):
        raise ValueError("Choose a destination separate from the mapped source GGUF")
    snapshot = {name: (m.shadows.detach().to("cpu", copy=True), m.scales.detach().to("cpu", copy=True))
                for name, m in model.selected.items()}

    def write(temp):
        shutil.copyfile(model.source.path, temp)
        with temp.open("r+b") as stream:
            for name, (shadows, scales) in snapshot.items():
                m = model.selected[name]
                original = model.source.blocks(m.tensor)
                stream.seek(m.tensor.offset)
                for start, end in m.tiles():
                    codes, d = hard_tile(shadows[start:end], scales[start:end])
                    old_codes, _ = unpack(original[start:end])
                    packed = _patch_blocks(original[start:end], old_codes, codes, d)
                    stream.write(packed.tobytes())
        report = verify(model, temp)
        if validate is not None:
            report["runtime"] = validate(temp)
        return report

    return _atomically_write(destination, write)


def _lora_tensors(model):
    for name, layer in model.selected.items():
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            a = layer.lora.effective_a(cpu=True).contiguous().numpy()
        yield name + ".lora_a", a
        yield name + ".lora_b", layer.lora.b.weight.detach().cpu().numpy()


def verify_lora(model, path):
    """Verify an FP32 Prism sidecar against its source and checkpoint."""
    adapter = GGUF(path)
    expected = {
        "general.architecture": model.source.meta["general.architecture"],
        "general.type": "adapter", "adapter.type": "lora",
        "adapter.lora.alpha": float(np.float32(model.lora_alpha)),
        "bonsai.source.sha256": model.source.digest(),
    }
    if any(adapter.meta.get(k) != v for k, v in expected.items()):
        raise ValueError("LoRA adapter metadata mismatch")
    if len(adapter.tensors) != 2 * len(model.selected):
        raise ValueError("Unexpected LoRA tensor count")
    for name, value in _lora_tensors(model):
        if (name not in adapter.tensors or not np.isfinite(value).all()
                or not np.array_equal(adapter.f32(adapter.tensors[name]), value)):
            raise ValueError(f"Invalid LoRA tensor {name}")
    return {"source_sha256": model.source.digest(), "gguf_sha256": adapter.digest(),
            "rank": model.lora_rank, "tensors": len(adapter.tensors), "bytes": len(adapter.data)}


def export_lora(model, destination, *, validate=None):
    """Write a standalone Prism adapter without requantizing the base."""
    if not model.lora_rank:
        raise ValueError("No LoRA adapter is attached")
    destination = Path(destination)
    if destination.resolve() == model.source.path or (
            destination.exists() and destination.samefile(model.source.path)):
        raise ValueError("Choose a destination separate from the mapped source GGUF")
    from gguf import GGUFWriter

    def write(temp):
        writer = GGUFWriter(temp, model.source.meta["general.architecture"])
        try:
            writer.add_type("adapter")
            writer.add_string("adapter.type", "lora")
            writer.add_float32("adapter.lora.alpha", model.lora_alpha)
            writer.add_string("bonsai.source.sha256", model.source.digest())
            for name, value in _lora_tensors(model):
                writer.add_tensor(name, value)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        report = verify_lora(model, temp)
        if validate is not None:
            report["runtime"] = validate(temp)
        return report

    return _atomically_write(destination, write)
