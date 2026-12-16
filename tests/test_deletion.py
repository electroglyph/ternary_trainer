import numpy as np
import pytest
import torch

from bonsai_trainer import BonsaiForCausalLM
from bonsai_trainer.codec import unpack
from bonsai_trainer.deletion import calibrate, retention_backward

NAME = "blk.0.ffn_gate.weight"


def build(path, name=NAME):
    return BonsaiForCausalLM(path, trainable=[name], deletion=True, train_codes=False,
                             train_scales=False, precision="float32", tile_rows=71)


def test_deletion_gradient(miniature):
    model = build(miniature).train()
    gate = model.selected[NAME]
    torch.manual_seed(0)
    calibrate(model, [torch.tensor([1, 2, 3])], eta=0.1)
    assert model.training
    w = gate.base(0, gate.rows)
    assert 0.09 < (gate.logits[w != 0] <= 0).float().mean() < 0.11
    assert [p for p in model.parameters() if p.requires_grad] == [gate.logits]
    x = torch.randn(3, gate.width, requires_grad=True)
    gate(x, rotated=True).sum().backward()
    retention_backward(model, 1e-5)
    expected = w * torch.sigmoid(gate.logits * gate.alpha)
    loss = (x @ expected.T).sum() - 1e-5 * expected.square().sum()
    dx, dg = torch.autograd.grad(loss, (x, gate.logits))
    torch.testing.assert_close(gate.logits.grad, dg)
    torch.testing.assert_close(x.grad, dx)
    assert not gate.logits.grad[w == 0].any()


def test_hard_deletion_export(miniature, tmp_path):
    model = build(miniature).eval()
    gate = model.selected[NAME]
    with torch.no_grad():
        gate.logits[:, ::3] = -0.01
        gate.logits[:, 1::3] = 0
    dest = tmp_path / "masked.gguf"
    report = model.export_ptq1_gguf(dest)
    reloaded = BonsaiForCausalLM(dest, precision="float32").eval()
    codes, scales = unpack(model.source.blocks(gate.tensor))
    new, delta = unpack(reloaded.source.blocks(gate.tensor))
    target = codes * (gate.logits.detach().numpy().reshape(codes.shape) > 0)
    np.testing.assert_array_equal(new, target)
    np.testing.assert_array_equal(delta.view("u2"), scales.view("u2"))
    assert report["changes"][NAME]["trit_flips"] == np.count_nonzero(codes != target) > 0
    ids = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(model(ids).logits, reloaded(ids).logits)
    gate.alpha = 765.0
    model.save_pretrained(tmp_path)
    restored = BonsaiForCausalLM.from_pretrained(tmp_path).eval()
    assert restored.selected[NAME].alpha == 765.0
    torch.testing.assert_close(model(ids).logits, restored(ids).logits)
    with torch.no_grad():
        gate.logits[0, 0] = torch.nan
    before = dest.read_bytes()
    with pytest.raises(ValueError, match="Nonfinite"):
        model.export_ptq1_gguf(dest)
    assert dest.read_bytes() == before


def test_gate_only(miniature):
    with pytest.raises(ValueError, match="FFN gates"):
        build(miniature, "blk.0.ffn_up.weight")
    with pytest.raises(ValueError, match="FFN gates"):
        BonsaiForCausalLM(miniature, trainable=NAME, deletion=True)
