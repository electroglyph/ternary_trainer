import gguf
import numpy as np
import pytest
import torch

from bonsai_trainer import BonsaiForCausalLM
from bonsai_trainer.codec import pack, unpack
from bonsai_trainer.weights import fwht


def test_tq_reference():
    trits = np.random.default_rng(42).integers(-1, 2, (17, 3, 256), dtype=np.int8)
    scales = np.full((17, 3), 0.25, dtype=np.float16)
    blocks = pack(trits, scales)
    ref = (trits * scales[..., None]).reshape(17, -1).astype(np.float32)
    kind = gguf.GGMLQuantizationType.TQ1_0
    np.testing.assert_array_equal(blocks.reshape(17, -1), gguf.quantize(ref, kind))
    np.testing.assert_array_equal(unpack(blocks)[0], trits)
    if torch.cuda.is_available():
        from bonsai_trainer.kernels import dequant
        actual = dequant(torch.from_numpy(blocks).cuda(), torch.float32)
        np.testing.assert_array_equal(actual.cpu().numpy(), ref)


@pytest.mark.parametrize("miniature", [256], indirect=True)
def test_post_rotation_training_and_export(miniature, tmp_path):
    name = "blk.0.ffn_down.weight"
    model = BonsaiForCausalLM(miniature, trainable=[name], precision="float32")
    m = model.selected[name]
    x = torch.arange(512).float()[None]
    assert torch.equal(m.rotate(x), fwht(x, 128) * m.signs)
    m(x).sum().backward()
    assert m.shadows.grad.shape == (256, 2, 256)
    assert m.scales.grad.abs().max() > 0
    assert model.embed_tokens(torch.empty(0, dtype=torch.long)).shape == (0, 256)
    assert model.embed_tokens(torch.arange(3)).shape == (3, 256)
    assert model.lm_head(torch.ones(2, 256)).shape == (2, 20)
    with torch.no_grad():
        m.shadows[0, 0, -1] = 1 if m.shadows[0, 0, -1] != 1 else -1
    model.save_pretrained(tmp_path / "masters")
    restored = BonsaiForCausalLM.from_pretrained(tmp_path / "masters", source=miniature)
    torch.testing.assert_close(restored.selected[name](x), m(x))
    path = tmp_path / "renamed.gguf"
    report = model.export_ptq1_gguf(path)
    assert report["changes"][name]["trit_flips"] == 1
    copy = BonsaiForCausalLM(path, precision="float32")
    torch.testing.assert_close(copy.layers[0].ffn_down(x), m(x))
    with pytest.raises(ValueError, match="non-ternary"):
        BonsaiForCausalLM(path, trainable=["output.weight"])
    copy.source.meta["qwen35.attention.recurrent_layers"][0] = False
    with pytest.raises(ValueError, match="overrides"):
        BonsaiForCausalLM(copy.source)


@pytest.mark.parametrize("miniature", [128, 256], indirect=True)
def test_small_recurrent_vectors(miniature, monkeypatch):
    from bonsai_trainer import graph

    block = BonsaiForCausalLM(miniature, precision="float32").layers[0]
    block.qkv.register_forward_hook(lambda m, args, out: torch.full_like(out, 1e-4))
    captured = []
    scan = graph.delta_scan

    def record(q, k, *args):
        captured.extend((q, k))
        return scan(q, k, *args)

    monkeypatch.setattr(graph, "delta_scan", record)
    s = block.spec
    block.linear_attention(torch.ones(1, s.hidden), 1)
    raw = torch.nn.functional.silu(block.conv[0, -1] * 1e-4)
    squared = s.key_dim * raw.square()
    denominator = ((squared + s.eps).sqrt() if block.qkv.group_size == 256
                   else squared.sqrt().clamp_min(s.eps))
    assert len(captured) == 2
    for vector in captured:
        torch.testing.assert_close(vector, (raw / denominator).expand_as(vector))
