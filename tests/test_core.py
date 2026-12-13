import ctypes
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from bonsai_trainer import (
    BonsaiForCausalLM, install_projection, normalize_token_gradients, parameter_groups, projected_adamw,
)
from bonsai_trainer.codec import pack, unpack
from bonsai_trainer.gguf import GGUF
from bonsai_trainer.graph import delta_scan, tiled_to_grouped
from bonsai_trainer.persistence import verify
from bonsai_trainer.training import target_count
from bonsai_trainer.weights import fwht, ste_lookup


def _str(s):
    s = s.encode()
    return struct.pack("<Q", len(s)) + s


def _scalar(x):
    if isinstance(x, str):
        return 8, _str(x)
    if isinstance(x, bool):
        return 7, struct.pack("<?", x)
    if isinstance(x, float):
        return 6, struct.pack("<f", x)
    return 5, struct.pack("<i", x)


@pytest.fixture
def miniature(tmp_path):
    """A two-layer graph in the same layout, including immutable draft tensors."""
    path = tmp_path / "tiny.gguf"
    m = {
        "general.architecture": "qwen35", "general.file_type": 143,
        **{f"qwen35.{k}": v for k, v in {
            "block_count": 3, "nextn_predict_layers": 1, "full_attention_interval": 2,
            "embedding_length": 128, "feed_forward_length": 256, "attention.head_count": 4,
            "attention.head_count_kv": 2, "attention.key_length": 32, "attention.value_length": 32,
            "ssm.group_count": 2, "ssm.state_size": 32, "ssm.time_step_rank": 4,
            "ssm.inner_size": 128, "ssm.conv_kernel": 4, "attention.layer_norm_rms_epsilon": 1e-6,
            "context_length": 128, "rope.dimension_count": 16, "rope.freq_base": 1e7,
            "rope.dimension_sections": [3, 3, 2, 0],
        }.items()},
        **{f"prism.hadamard.{k}": v for k, v in {
            "version": 1, "transform": "normalized-sylvester-walsh-hadamard",
            "axis": "input-last-dimension", "sign_mode": "explicit", "gdn_v_grouped": True,
            "block_size": 128, "sign_widths": [128, 256], "sign_values": [-1, 1] * 192,
            "inverse_weight_names": ["token_embd.weight"],
        }.items()},
        "tokenizer.ggml.tokens": [chr(97 + i) for i in range(20)],
        "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1,
        "tokenizer.ggml.padding_token_id": 0,
    }
    shapes = {"token_embd.weight": (143, (20, 128)), "output.weight": (143, (20, 128)),
              "output_norm.weight": (0, (128,))}
    for layer in range(3):
        packed = 2 if layer == 2 else 143
        p = f"blk.{layer}."

        def add(kind, entries):
            for name, shape in entries.items():
                shapes[p + name] = (kind, shape)

        add(0, {"attn_norm.weight": (128,), "post_attention_norm.weight": (128,)})
        add(packed, {"ffn_down.weight": (128, 256), "ffn_up.weight": (256, 128),
                     "ffn_gate.weight": (256, 128)})
        if layer == 0:
            add(packed, {"attn_qkv.weight": (256, 128), "attn_gate.weight": (128, 128),
                         "ssm_out.weight": (128, 128)})
            add(0, {"ssm_a": (4,), "ssm_alpha.weight": (4, 128), "ssm_beta.weight": (4, 128),
                    "ssm_conv1d.weight": (256, 4), "ssm_dt.bias": (4,), "ssm_norm.weight": (32,)})
        else:
            add(packed, {"attn_q.weight": (256, 128), "attn_k.weight": (64, 128),
                         "attn_v.weight": (64, 128), "attn_output.weight": (128, 128)})
            add(0, {"attn_q_norm.weight": (32,), "attn_k_norm.weight": (32,)})
        if layer == 2:
            add(2, {"nextn.eh_proj.weight": (128, 256)})
            add(0, {"nextn.enorm.weight": (128,), "nextn.hnorm.weight": (128,),
                    "nextn.shared_head_norm.weight": (128,)})
    m["prism.hadamard.weight_names"] = [
        name for name, (kind, _) in shapes.items() if kind == 143 and name != "token_embd.weight"
    ]
    fields = bytearray()
    for name, val in m.items():
        if isinstance(val, list):
            subtype = _scalar(val[0])[0]
            data = struct.pack("<IQ", subtype, len(val)) + b"".join(_scalar(x)[1] for x in val)
            kind = 9
        else:
            kind, data = _scalar(val)
        fields += _str(name) + struct.pack("<I", kind) + data
    directory, payloads = bytearray(), bytearray()
    rng = np.random.default_rng(7)
    for name, (kind, shape) in shapes.items():
        payloads += bytes(-len(payloads) % 32)
        directory += _str(name) + struct.pack("<I", len(shape))
        directory += struct.pack("<" + "Q" * len(shape), *shape[::-1])
        directory += struct.pack("<IQ", kind, len(payloads))
        if kind == 0:
            val = -0.1 if name == "blk.0.ssm_a" else 0.1
            payloads += np.full(shape, val, dtype="<f4").tobytes()
        elif kind == 2:
            payloads += bytes(int(np.prod(shape)) // 32 * 18)
        else:
            groups = (shape[0], shape[1] // 128)
            codes = rng.integers(-1, 2, (*groups, 128), dtype=np.int8)
            scales = rng.uniform(0.01, 0.1, groups).astype("<f2")
            payloads += pack(codes, scales).tobytes()
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(shapes), len(m)) + fields + directory
    path.write_bytes(header + bytes(-len(header) % 32) + payloads)
    return path


def test_codec_lane_space_and_c_reference():
    rng = np.random.default_rng(1)
    q = rng.integers(-1, 2, (243, 128), dtype=np.int8)
    for i in range(243):
        digits = np.array([i // 3**k % 3 - 1 for k in reversed(range(5))])
        q[i, :80] = np.repeat(digits, 16)
        q[i, 80:120] = np.repeat(digits, 8)
        q[i, 120:] = np.repeat(digits[1:], 2)
    d = np.full(243, 0.125, dtype="<f2")
    d[0] = -0.0
    packed = pack(q, d)
    codes, scales = unpack(packed)
    np.testing.assert_array_equal(codes, q)
    np.testing.assert_array_equal(scales.view(np.uint16), d.view(np.uint16))
    c_lib = os.environ.get("BONSAI_GGML_BASE")
    if c_lib:
        decode = ctypes.CDLL(c_lib).dequantize_row_ptq1_0
        decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        decode.restype = None
        decoded = np.empty_like(q, dtype=np.float32)
        decode(packed.ctypes.data, decoded.ctypes.data, q.size)
        np.testing.assert_array_equal(decoded, q * d[:, None])


def test_rotation_and_adjoint():
    h = torch.ones(1, 1)
    for _ in range(10):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    h /= 32
    torch.manual_seed(3)
    x = torch.randn(2, 2048, requires_grad=True)
    signs = torch.sign(torch.randn(2048))
    expected = ((x * signs).reshape(-1, 1024) @ h).reshape_as(x)
    result = fwht(x * signs)
    torch.testing.assert_close(result, expected, atol=3e-6, rtol=3e-6)
    v = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad((result * v).sum(), x)[0], fwht(v) * signs)
    torch.testing.assert_close(fwht(fwht(x)), x, atol=5e-7, rtol=1e-6)
    torch.testing.assert_close(
        tiled_to_grouped(torch.arange(6).reshape(1, 6, 1), 2), torch.tensor([[0, 2, 4, 1, 3, 5]]),
    )


def test_delta_state_and_gradient():
    q = torch.tensor([[[1., 2.]], [[3., 4.]]], requires_grad=True)
    k = torch.tensor([[[2., 1.]], [[0.2, 0.4]]])
    v = torch.tensor([[[1., 3.]], [[2., 5.]]])
    decay, beta = torch.tensor([[0.9], [0.7]]), torch.tensor([[0.2], [0.8]])
    initial = torch.zeros(1, 2, 2)
    out, state = delta_scan(q, k, v, decay, beta, initial)
    a, mid = delta_scan(q[:1], k[:1], v[:1], decay[:1], beta[:1], initial)
    b, end = delta_scan(q[1:], k[1:], v[1:], decay[1:], beta[1:], mid)
    expected_mid = beta[0, 0] * torch.outer(v[0, 0], k[0, 0])
    m = decay[1, 0] * expected_mid
    expected_end = m + beta[1, 0] * torch.outer(v[1, 0] - m @ k[1, 0], k[1, 0])
    torch.testing.assert_close(mid[0], expected_mid)
    torch.testing.assert_close(state[0], expected_end)
    torch.testing.assert_close(state, end)
    torch.testing.assert_close(out, torch.cat((a, b)))
    torch.testing.assert_close(out[1, 0], expected_end @ q[1, 0] / 2**0.5)
    assert torch.autograd.grad(out.sum(), q)[0].abs().min() > 0


def test_tiled_grad_and_embedding_duplicates(miniature):
    names = ("blk.0.ffn_down.weight", "token_embd.weight")
    model = BonsaiForCausalLM(miniature, trainable=names, precision="float32", tile_rows=13)
    matrix = model.selected[names[0]]
    x = torch.randn(3, 256, requires_grad=True)
    dy = torch.randn(3, 128)
    y = matrix(x)
    grads = torch.autograd.grad((y * dy).sum(), (x, matrix.shadows, matrix.scales))
    rotated = matrix.rotate(x)
    ref = F.linear(rotated, ste_lookup(matrix.shadows, matrix.scales))
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
    expected = torch.autograd.grad((ref * dy).sum(), (x, matrix.shadows, matrix.scales))
    for a, b in zip(grads, expected):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=4e-6)

    table = model.get_input_embeddings()
    ids = torch.tensor([2, 2, 4])
    got = torch.autograd.grad(table(ids).sum(), table.shadows)[0]
    single = torch.autograd.grad(table(ids[-2:]).sum(), table.shadows)[0]
    torch.testing.assert_close(got[2], 2 * single[2])
    torch.testing.assert_close(got[4], single[4])
    assert got[1].count_nonzero() == 0


@pytest.mark.parametrize("rank", [0, 4])
def test_transformers_trainer_update_and_reload(miniature, tmp_path, rank):
    pytest.importorskip("accelerate")
    from transformers import Trainer, TrainingArguments

    name = "blk.0.ffn_down.weight"
    model = BonsaiForCausalLM(miniature, trainable=name, train_scales=False, precision="float32", lora_rank=rank)

    def trained_weight(m):
        layer = m.selected[name]
        return layer.lora.b.weight if rank else layer.shadows

    weight = trained_weight(model)
    before = weight.detach().clone()
    ids = [1, 2, 3, 4]
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, report_to=[], max_steps=1,
            save_steps=1, gradient_checkpointing=True, per_device_train_batch_size=1,
        ),
        train_dataset=[{"input_ids": ids, "labels": ids}],
        optimizers=(projected_adamw(model), None),
    )
    trainer.train()
    assert not torch.equal(before, weight)
    if not rank:
        assert weight.abs().max() <= 1
    restored = BonsaiForCausalLM.from_pretrained(tmp_path / "checkpoint-1")
    assert torch.equal(trained_weight(restored), weight)


def test_graph_training_export_atomic_and_resume(miniature, tmp_path):
    name = "blk.0.ffn_down.weight"
    model = BonsaiForCausalLM(miniature, trainable=[name], precision="float32", scan_chunk=2)
    model.gradient_checkpointing_enable()
    x = torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]])
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]])
    out = model(x, attention_mask=mask, labels=x)
    parts = [model(x[:1], labels=x[:1]), model(x[1:, -2:], labels=x[1:, -2:])]
    torch.testing.assert_close(out.loss, (parts[0].loss * 3 + parts[1].loss) / 4)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    out.loss.backward()
    full = [p.grad.clone() for p in params]
    model.zero_grad(set_to_none=True)
    for tokens in [x[:1], x[1:, -2:]]:
        (model(tokens, labels=tokens).loss * target_count(tokens)).backward()
    assert normalize_token_gradients(params, 4)
    for p, expected in zip(params, full):
        torch.testing.assert_close(p.grad, expected, rtol=2e-4, atol=2e-8)
    for p in params:
        assert p.grad.count_nonzero() > 0
    opt = torch.optim.AdamW(parameter_groups(model, shadow_lr=0.6), foreach=False)
    install_projection(opt, model)
    opt.step()
    after = model(x, attention_mask=mask).logits.detach()
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt)
    candidate = tmp_path / "out.gguf"
    candidate.write_text("existing accepted file")

    def fail(path):
        assert GGUF(path).tensors == model.source.tensors
        raise RuntimeError("rejected by runtime")

    with pytest.raises(RuntimeError, match="rejected"):
        model.export_ptq1_gguf(candidate, validate=fail)
    assert candidate.read_text() == "existing accepted file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt", "out.gguf", "tiny.gguf"]
    report = model.export_ptq1_gguf(candidate)
    assert report["changes"][name]["trit_flips"] > 0
    clone = BonsaiForCausalLM.from_pretrained(ckpt)
    assert report == verify(clone, candidate)
    imported = BonsaiForCausalLM(candidate, precision="float32")
    for loaded in (clone, imported):
        torch.testing.assert_close(loaded(x, attention_mask=mask).logits, after, rtol=0, atol=0)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        BonsaiForCausalLM.from_pretrained(ckpt, source=candidate)
    with pytest.raises(ValueError, match="left or right"):
        clone(x, attention_mask=torch.tensor([[1, 0, 1, 1], [1, 1, 1, 1]]))
    empty = clone(x, attention_mask=torch.zeros_like(x), labels=x)
    assert empty.loss.item() == 0 and empty.logits.count_nonzero() == 0
    empty.loss.backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_unpack_against_host():
    pytest.importorskip("triton")
    from bonsai_trainer.kernels import dequant
    rng = np.random.default_rng(193)
    q = rng.integers(-1, 2, (7, 3, 128), dtype=np.int8)
    scales = rng.uniform(0.000003, 0.45, (7, 3)).astype("<f2")
    scales[0, 0] = np.float16(0.000003)
    scales[0, 1] = np.float16(-0.0)
    blocks = torch.from_numpy(pack(q, scales)).cuda()
    expected = torch.from_numpy((q * scales.astype(np.float32)[..., None]).reshape(7, 384))
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        torch.testing.assert_close(dequant(blocks, dtype).cpu(), expected.to(dtype), rtol=0, atol=0)


def test_residual_api_and_scalar_embedding(miniature):
    model = BonsaiForCausalLM(miniature, trainable="token_embd.weight", precision="float32")
    ids = torch.tensor([1, 2, 3])
    captured = {}
    def capture(module, args, output):
        captured[1] = output[-1].detach()
    hook = model.layers[1].register_forward_hook(capture)
    model(ids[None])
    hook.remove()
    torch.testing.assert_close(model.last_token_residuals(ids, [1])[1], captured[1])
    torch.testing.assert_close(model.embed_tokens(ids[0]), model.embed_tokens(ids[:1])[0])


def test_bfloat16_shadow_gradient_uses_compute_operands(miniature):
    name = "blk.0.ffn_down.weight"
    model = BonsaiForCausalLM(miniature, trainable=[name], precision="bfloat16")
    matrix = model.selected[name]
    x = torch.randn(7, matrix.width)
    dy = torch.randn(7, matrix.rows)
    matrix(x, rotated=True).backward(dy)
    g = (dy.bfloat16().float().T @ x.bfloat16().float()).reshape_as(matrix.shadows)
    torch.testing.assert_close(matrix.shadows.grad, g * matrix.scales.half().float().unsqueeze(-1))


def test_lora_checkpoint_and_sidecar(miniature, tmp_path):
    from bonsai_trainer import diagnostics

    names = ["blk.0.attn_qkv.weight", "blk.0.ffn_up.weight", "blk.1.attn_q.weight", "blk.1.ffn_down.weight"]
    model = BonsaiForCausalLM(miniature, trainable=names, lora_rank=4, lora_alpha=8,
                             lora_dropout=0.05, precision="float32")
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    base = BonsaiForCausalLM(miniature, precision="float32")(ids).logits
    assert torch.equal(model(ids).logits, base)
    assert all(m.shadows is None and m.scales is None for m in model.selected.values())
    assert all(".lora." in key for key in model.state_dict())
    optimizer = projected_adamw(model, lora_lr=0.001)
    assert all(g["lr"] == 0.001 for g in optimizer.param_groups)
    model.gradient_checkpointing_enable()
    model.train()
    for _ in range(2):
        optimizer.zero_grad()
        model(ids, labels=ids).loss.backward()
        optimizer.step()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(d["delta_norm"] > 0 for d in diagnostics(model).values())
    model.eval()
    expected = model(ids).logits
    assert not torch.equal(expected, base)
    with model.disable_adapter():
        with model.disable_adapter():
            assert torch.equal(model(ids).logits, base)
        assert torch.equal(model(ids).logits, base)
    assert torch.equal(model(ids).logits, expected)
    model.save_pretrained(tmp_path)
    restored = BonsaiForCausalLM.from_pretrained(tmp_path).eval()
    assert restored.lora_dropout == 0.05
    assert torch.equal(restored(ids).logits, expected)
    dest = tmp_path / "writer.gguf"
    assert restored.export_lora_gguf(dest) == verify(model, dest)
    with pytest.raises(ValueError, match="separate"):
        model.export_lora_gguf(miniature)
    with pytest.raises(ValueError, match="export_lora"):
        model.export_ptq1_gguf(dest)
    with torch.no_grad():
        model.selected[names[0]].lora.b.weight.add_(1)
    with pytest.raises(ValueError, match="Invalid LoRA"):
        verify(model, dest)


def test_lora_unrotated_input(miniature):
    name = "blk.0.ffn_gate.weight"
    model = BonsaiForCausalLM(miniature, trainable=name, lora_rank=4, lora_alpha=6, precision="float32")
    layer = model.selected[name]
    x = torch.randn(3, layer.width)
    with model.disable_adapter():
        base = layer(x)
    with torch.no_grad():
        layer.lora.b.weight.normal_()
    expected = base + 1.5 * F.linear(F.linear(x, layer.lora.a.weight), layer.lora.b.weight)
    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(layer(layer.rotate(x), rotated=True, original=x), expected)
    with pytest.raises(ValueError, match="original"):
        layer(layer.rotate(x), rotated=True)


@pytest.mark.parametrize("kwargs", [
    {"lora_rank": -1}, {"lora_alpha": 2}, {"lora_rank": 4, "train_codes": True},
    {"lora_rank": 4, "lora_dropout": 1}, {"lora_rank": 4, "lora_alpha": float("nan")},
])
def test_invalid_lora(miniature, kwargs):
    with pytest.raises(ValueError):
        BonsaiForCausalLM(miniature, trainable="blk.0.ffn_up.weight", **kwargs)
