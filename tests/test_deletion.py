import numpy as np
import pytest
import torch

from bonsai_trainer import BonsaiForCausalLM, projected_adamw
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


@pytest.mark.parametrize("codes, scales", [(True, True), (True, False), (False, True)])
def test_joint_head_and_deletion(miniature, tmp_path, codes, scales):
    model = BonsaiForCausalLM(
        miniature, trainable=[NAME, "output.weight"], deletion=True,
        train_codes=codes, train_scales=scales, precision="float32", tile_rows=11,
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.manual_seed(37)
    calibrate(model, [ids[0]], eta=0.1)
    gate = model.deletion_gates[NAME]
    gate.alpha = 151.
    head = model.lm_head
    opt = projected_adamw(model, mask_lr=0.0004)
    assert {g["master"] for g in opt.param_groups} == (
        {"mask"} | ({"trits"} if codes else set()) | ({"scales"} if scales else set())
    )
    params = [p for p in model.parameters() if p.requires_grad]
    expected = torch.autograd.grad(model(ids, labels=ids).loss, params)
    model(ids, labels=ids, loss_chunk_size=2).loss.backward()
    for p, grad in zip(params, expected):
        torch.testing.assert_close(p.grad, grad, atol=1e-6, rtol=1e-4)
        assert grad.count_nonzero()
    before = [p.detach().clone() for p in params]
    retention_backward(model, 1e-5)
    for p, grad in zip(params, expected):
        if p is not gate.logits:
            torch.testing.assert_close(p.grad, grad, atol=1e-6, rtol=1e-4)
    opt.step()
    assert all(not torch.equal(p, old) for p, old in zip(params, before))
    assert head.shadows.abs().max() <= 1 and head.scales.min() >= 0
    if codes:
        # One small AdamW step need not cross a rounding boundary.
        with torch.no_grad():
            head.shadows[0].fill_(1)
            head.shadows[1].fill_(-1)
    model.save_pretrained(tmp_path)
    restored = BonsaiForCausalLM.from_pretrained(tmp_path)
    assert restored.deletion_gates[NAME].alpha == gate.alpha
    assert restored.lm_head.shadows.requires_grad == codes
    assert restored.lm_head.scales.requires_grad == scales
    torch.testing.assert_close(restored(ids).logits, model(ids).logits)
    dest = tmp_path / "mixed.gguf"
    changes = restored.export_ptq1_gguf(dest)["changes"]
    assert changes[NAME]["trit_flips"] and not changes[NAME]["changed_scales"]
    assert bool(changes["output.weight"]["trit_flips"]) == codes
    assert bool(changes["output.weight"]["changed_scales"]) == scales
    reloaded = BonsaiForCausalLM(dest, precision="float32", tile_rows=11).eval()
    torch.testing.assert_close(model.eval()(ids).logits, reloaded(ids).logits)


def test_invalid_joint_selection(miniature):
    with pytest.raises(ValueError, match="output.weight"):
        BonsaiForCausalLM(miniature, trainable=[NAME, "output.weight"], deletion=True,
                          train_codes=False, train_scales=False)
    with pytest.raises(ValueError, match="FFN gates"):
        BonsaiForCausalLM(miniature, trainable="output.weight", deletion=True)
