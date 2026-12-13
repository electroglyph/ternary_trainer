import json
import sys

import pytest
import torch

from bonsai_trainer import (
    BonsaiForCausalLM, calibrate_nb_lora, diagnostics, nb_lora_residual_energy, projected_adamw,
)
from bonsai_trainer.cli import main
from bonsai_trainer.gguf import GGUF
from bonsai_trainer.nb_lora import NullBasisLoRA, _Moments
from bonsai_trainer.persistence import verify

ANCHORS = [
    {"input_ids": [1, 4, 2, 7, 3], "reasoning_mask": [0, 1, 1, 0, 0]},
    {"input_ids": [8, 3, 1], "reasoning_mask": [0, 0, 1]},
]
TARGETS = ["blk.0.attn_qkv.weight", "blk.0.ffn_up.weight", "blk.1.ffn_down.weight", "output.weight"]


@pytest.mark.parametrize("count,energy", [(4, 0.99), (24, 0.5), (24, 0.90)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_spectral_constraint_and_derivatives(count, energy, device):
    # Known singular spectrum with a non-axis-aligned right singular basis.
    rng = torch.Generator().manual_seed(43)
    v = torch.linalg.qr(torch.randn(16, 16, generator=rng)).Q
    scales = torch.linspace(1, 0.5, 16)
    rows = torch.diag(scales) @ v.T
    rows = torch.cat((rows, torch.zeros(8, 16)))[:count]
    stats = _Moments(16)
    for chunk in rows.split(3):
        stats.add(chunk)
    p, actual, basis, tau = stats.solve(energy)
    spectrum = scales[:count].square().cumsum(0)
    assert p == int(torch.searchsorted(spectrum / spectrum[-1], energy)) + 1
    assert actual == pytest.approx(float(spectrum[p - 1] / spectrum[-1]), abs=1e-6)
    assert (tau is None) == (p > 8)
    adapter = NullBasisLoRA(16, 8, 2, 3, 0, p, "qr" if tau is not None else "dense")
    adapter.basis.copy_(basis)
    if tau is not None:
        adapter.tau.copy_(tau)
    adapter.to(device)
    with torch.no_grad():
        adapter.b.weight.normal_()
    x = torch.randn(5, 16, device=device, requires_grad=True)
    null = adapter.coordinates(torch.eye(16, device=device)).detach()
    torch.testing.assert_close(null @ null.T, (v[:, p:] @ v[:, p:].T).to(device), atol=3e-6, rtol=1e-5)
    expected = (x @ null @ adapter.c.weight.T @ adapter.b.weight.T) * 1.5
    output = adapter(x)
    torch.testing.assert_close(output, expected)
    args = (x, adapter.c.weight, adapter.b.weight)
    for grad, reference in zip(torch.autograd.grad(output.sum(), args), torch.autograd.grad(expected.sum(), args)):
        torch.testing.assert_close(grad, reference, atol=1e-5, rtol=1e-5)
    adapter.dropout.p = 0.5
    torch.testing.assert_close(adapter(v[:, :p].T.to(device)), x.new_zeros(p, 8), atol=1e-5, rtol=0)


def test_calibration_training_resume_and_export(miniature, tmp_path):
    model = BonsaiForCausalLM(miniature, trainable=TARGETS, lora_rank=4, lora_alpha=8, precision="float32")
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    base = model(ids).logits.detach()
    original = {}
    # Capture the actual LoRA inputs independently of the calibration hooks.
    hooks = [m.lora.register_forward_pre_hook(
        lambda module, args, n=n: original.setdefault(n, []).append(args[0].detach())
    ) for n, m in model.selected.items()]
    for example in ANCHORS:
        model(torch.tensor([example["input_ids"]]))
    for hook in hooks:
        hook.remove()
    config = calibrate_nb_lora(model, iter(ANCHORS))
    assert config["examples"] == 2 and config["tokens"] == 3
    assert model.training and model(ids).logits.equal(base)
    leakage = nb_lora_residual_energy(model, ANCHORS)
    assert all(value <= 0.010001 for value in leakage.values())
    protected = {}
    for name, layer in model.selected.items():
        h = torch.cat([x[torch.tensor(e["reasoning_mask"]).bool()] for e, x in zip(ANCHORS, original[name])])
        p = config["modules"][name]["protected"]
        protected[name] = torch.linalg.svd(h, full_matrices=False).Vh[:p].T
        assert leakage[name] == pytest.approx(1 - config["modules"][name]["protected_energy"], abs=2e-6)
    assert all(k.endswith((".b.weight", ".c.weight")) for k, _ in model.named_parameters())
    model.gradient_checkpointing_enable()
    opt = projected_adamw(model, lora_lr=0.002)
    for _ in range(3):
        opt.zero_grad()
        model(ids, labels=ids).loss.backward()
        opt.step()
        for name, layer in model.selected.items():
            assert (layer.lora.effective_a() @ protected[name]).abs().max() < 1e-5
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(t["delta_norm"] > 0 for t in diagnostics(model).values())
    model.eval()
    trained = model(ids).logits
    assert not trained.equal(base)
    with model.disable_adapter():
        assert model(ids).logits.equal(base)
    model.save_pretrained(tmp_path)
    reloaded = BonsaiForCausalLM.from_pretrained(tmp_path).eval()
    assert reloaded.nb_lora == config
    assert reloaded(ids).logits.equal(trained)
    path = tmp_path / "style.gguf"
    assert reloaded.export_lora_gguf(path) == verify(model, path)
    gguf = GGUF(path)
    folded = BonsaiForCausalLM(miniature, trainable=TARGETS, lora_rank=4, lora_alpha=8, precision="float32")
    with torch.no_grad():
        for name, layer in folded.selected.items():
            for suffix, weight in [("a", layer.lora.a.weight), ("b", layer.lora.b.weight)]:
                weight.copy_(torch.from_numpy(gguf.f32(gguf.tensors[name + ".lora_" + suffix]).copy()))
    torch.testing.assert_close(folded(ids).logits, trained)
    with pytest.raises(ValueError, match="fresh"):
        calibrate_nb_lora(reloaded, ANCHORS)


@pytest.mark.parametrize("bad", [
    [], [{"input_ids": [], "reasoning_mask": []}],
    [{"input_ids": [20], "reasoning_mask": [1]}],
    [{"input_ids": [1, 2], "reasoning_mask": [1]}],
    [{"input_ids": [1, 2], "reasoning_mask": [0, 0]}],
    [{"input_ids": [1, 2], "reasoning_mask": [1, 2]}],
    [{"input_ids": [1, 2], "reasoning_mask": [1, 1], "attention_mask": [1, 0]}],
])
def test_calibration_failure_is_recoverable(miniature, bad):
    m = BonsaiForCausalLM(miniature, trainable=TARGETS, lora_rank=2).eval()
    with pytest.raises(ValueError):
        calibrate_nb_lora(m, bad)
    assert m.nb_lora is None and not m.training
    assert all(not layer._forward_pre_hooks and layer.lora.enabled for layer in m.selected.values())
    calibrate_nb_lora(m, ANCHORS)


def test_rank_energy_and_trained_model_guards(miniature):
    m = BonsaiForCausalLM(miniature, trainable=TARGETS, lora_rank=128)
    for energy in (0, 1, float("nan")):
        with pytest.raises(ValueError, match="energy"):
            calibrate_nb_lora(m, ANCHORS, energy=energy)
    with pytest.raises(ValueError, match="null dimensions"):
        calibrate_nb_lora(m, ANCHORS)
    assert m.nb_lora is None
    with torch.no_grad():
        m.selected[TARGETS[0]].lora.b.weight.fill_(1)
    with pytest.raises(ValueError, match="zero B"):
        calibrate_nb_lora(m, ANCHORS)
    with pytest.raises(ValueError, match="fresh"):
        calibrate_nb_lora(BonsaiForCausalLM(miniature), ANCHORS)
    moments = _Moments(16)
    moments.add(torch.zeros(12, 16))
    with pytest.raises(ValueError, match="zero"):
        moments.solve(0.99)


def test_calibrate_cli(miniature, tmp_path, monkeypatch, capsys):
    anchors = tmp_path / "anchors.jsonl"
    anchors.write_text("\n".join(json.dumps(row) for row in ANCHORS))
    dest = tmp_path / "calibrated"
    monkeypatch.setattr(sys, "argv", ["bonsai-ptq", "calibrate-nb-lora", str(miniature), str(anchors),
                        str(dest), "--tensor", TARGETS[0], "--device", "cpu", "--validation", str(anchors)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["validation_residual_energy"][TARGETS[0]] <= 0.010001
    assert BonsaiForCausalLM.from_pretrained(dest).nb_lora == report["calibration"]


def test_resume_optimizer_and_frozen_basis(miniature, tmp_path):
    from copy import deepcopy

    model = BonsaiForCausalLM(miniature, trainable=TARGETS[:2], lora_rank=3, precision="float32")
    calibrate_nb_lora(model, ANCHORS)
    fixed = {k: v.clone() for k, v in model.state_dict().items() if k.endswith((".basis", ".tau"))}

    def update(m, optimizer):
        ids = torch.tensor([[3, 2, 7, 5]])
        optimizer.zero_grad()
        m(ids, labels=ids).loss.backward()
        optimizer.step()

    opt = projected_adamw(model)
    update(model, opt)
    model.save_pretrained(tmp_path)
    restored = BonsaiForCausalLM.from_pretrained(tmp_path)
    resumed = projected_adamw(restored)
    resumed.load_state_dict(deepcopy(opt.state_dict()))
    update(model, opt)
    update(restored, resumed)
    assert all(v.equal(restored.state_dict()[k]) for k, v in model.state_dict().items())
    assert fixed and all(v.equal(restored.state_dict()[k]) for k, v in fixed.items())


def test_nb_checkpoint_rejects_mismatched_source(miniature, tmp_path):
    model = BonsaiForCausalLM(miniature, trainable=TARGETS[0], lora_rank=4)
    calibrate_nb_lora(model, ANCHORS)
    model.save_pretrained(tmp_path)
    different = tmp_path / "different.gguf"
    different.write_bytes(miniature.read_bytes() + b"extra")
    with pytest.raises(ValueError, match="SHA-256"):
        BonsaiForCausalLM.from_pretrained(tmp_path, source=different)
