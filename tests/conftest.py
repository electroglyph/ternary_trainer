import struct

import numpy as np
import pytest

from bonsai_trainer.codec import pack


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
def miniature(tmp_path, request):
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
    group = getattr(request, "param", 128)
    if group == 256:
        m.update({"general.file_type": 36, "qwen35.embedding_length": 256,
                  "qwen35.ssm.inner_size": 256, "qwen35.ssm.time_step_rank": 8,
                  "qwen35.attention.head_count": 8, "qwen35.feed_forward_length": 512,
                  "qwen35.attention.recurrent_layers": [True, False, False],
                  "prism.hadamard.sign_mode": "explicit-post",
                  "prism.hadamard.sign_widths": [256, 512],
                  "prism.hadamard.sign_values": [-1, 1] * 384})
        del m["prism.hadamard.inverse_weight_names"]
        shapes = {n: (34 if k == 143 else k, tuple(2*d if d >= 128 else d for d in dims))
                  for n, (k, dims) in shapes.items() if not n.startswith("blk.2.")}
        shapes.update({"token_embd.weight": (10, (20, 256)), "output.weight": (11, (20, 256)),
                       "blk.0.attn_qkv.weight": (34, (384, 256)),
                       "blk.0.ssm_conv1d.weight": (0, (384, 4)), "blk.0.ssm_a": (0, (8,)),
                       "blk.0.ssm_dt.bias": (0, (8,)), "blk.0.ssm_alpha.weight": (1, (8, 256)),
                       "blk.0.ssm_beta.weight": (1, (8, 256))})
    m["prism.hadamard.weight_names"] = [
        name for name, (kind, _) in shapes.items() if kind in (143, 34) and name != "token_embd.weight"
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
        elif kind in (10, 11):
            payloads += bytes(shape[0] * (84 if kind == 10 else 110))
        elif kind == 1:
            payloads += np.full(shape, 0.1, dtype="<f2").tobytes()
        elif kind == 2:
            payloads += bytes(int(np.prod(shape)) // 32 * 18)
        else:
            groups = (shape[0], shape[1] // group)
            codes = rng.integers(-1, 2, (*groups, group), dtype=np.int8)
            scales = rng.uniform(0.01, 0.1, groups).astype("<f2")
            payloads += pack(codes, scales).tobytes()
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(shapes), len(m)) + fields + directory
    path.write_bytes(header + bytes(-len(header) % 32) + payloads)
    return path
