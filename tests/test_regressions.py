"""Cross-component regression tests for training, saves and evaluation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bonsai_trainer import BonsaiForCausalLM, CausalLabelCollator
from bonsai_trainer import cli
from bonsai_trainer.codec import pack, unpack
from bonsai_trainer.runtime import Prism, compare_logits


def _direct_model(path):
    return BonsaiForCausalLM(path, trainable="blk.1.ffn_up.weight", precision="float32")


def test_trainer_accumulation_matches_token_mean(miniature, tmp_path):
    pytest.importorskip("accelerate")
    from transformers import Trainer, TrainingArguments, default_data_collator

    model = _direct_model(miniature)
    rows = [
        dict(input_ids=[1, 2, 3, 4, 5], attention_mask=[1]*5, labels=[1, 2, 3, 4, 5]),
        dict(input_ids=[0, 0, 3, 4, 5], attention_mask=[0, 0, 1, 1, 1], labels=[0, 0, 3, -100, 5]),
    ]
    collator = CausalLabelCollator(default_data_collator)
    assert collator(rows)["labels"].tolist() == [[-100, 2, 3, 4, 5], [-100]*4 + [5]]
    scales = model.layers[1].ffn_up.scales
    initial = scales.detach().clone()
    reference = torch.autograd.grad(model(**default_data_collator(rows)).loss, scales)[0]
    opt = torch.optim.SGD(model.parameters(), lr=1.)
    trainer = Trainer(
        model=model, train_dataset=rows, data_collator=collator, optimizers=(opt, None),
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, max_steps=1, report_to=[],
                               per_device_train_batch_size=1, gradient_accumulation_steps=2,
                               max_grad_norm=0, save_strategy="no"),
    )
    trainer.train()
    torch.testing.assert_close(scales, initial - reference, rtol=1e-5, atol=1e-7)


def test_invalid_loss_inputs(miniature):
    model = _direct_model(miniature)
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError, match="vocabulary"):
        model(ids, labels=torch.tensor([[1, 2, model.spec.vocab]]))
    with pytest.raises(ValueError, match="token count"):
        model(ids, labels=ids, num_items_in_batch=0)
    out = model(ids, labels=torch.full_like(ids, -100), num_items_in_batch=0)
    assert out.loss.item() == 0
    out.loss.backward()


@pytest.mark.parametrize("kind", ["wrong_shape", "nonfinite"])
def test_bad_save_preserves_checkpoint(miniature, tmp_path, kind):
    m = _direct_model(miniature)
    m.save_pretrained(tmp_path)
    original = (tmp_path / "model.safetensors").read_bytes()
    state = m.state_dict()
    key = next(iter(state))
    state[key] = torch.zeros(1) if kind == "wrong_shape" else torch.full_like(state[key], torch.nan)
    with pytest.raises(ValueError):
        m.save_pretrained(tmp_path, state_dict=state)
    assert (tmp_path / "model.safetensors").read_bytes() == original
    BonsaiForCausalLM.from_pretrained(tmp_path)


def test_empty_codec_roundtrip():
    trits, scales = unpack(np.empty((3, 0, 28), dtype=np.uint8))
    assert trits.shape == (3, 0, 128)
    assert pack(trits, scales).shape == (3, 0, 28)


def test_parity_rejects_broadcast_and_nan():
    output = torch.ones(2, 3)
    with pytest.raises(ValueError, match="matching"):
        compare_logits(output, output[:1])
    with pytest.raises(ValueError, match="Nonfinite"):
        compare_logits(output, output * torch.nan)


def test_native_probe_long_input_and_scores(monkeypatch):
    probe = object.__new__(Prism)
    probe.executable = Path("probe")
    probe.gpu_layers = 99
    ids = [248046] * 262144

    def run(cmd, *, stdin):
        assert len(cmd) == 5 and cmd[-1] == "nll"
        assert list(map(int, stdin.split())) == ids
        np.ones(len(ids) - 1, dtype="<f8").tofile(cmd[3])

    monkeypatch.setattr(probe, "_run", run)
    assert probe.token_nll("base", ids).sum() == len(ids) - 1


def test_masked_prism_evaluation(miniature, tmp_path, monkeypatch):
    from argparse import Namespace

    class Probe:
        commit = "fixture"

        def token_nll(self, path, ids):
            return np.array([10., 5., 1.])

    monkeypatch.setattr(cli, "_prism", lambda *_: Probe())
    path = tmp_path / "eval.jsonl"
    args = Namespace(source=miniature, candidate=miniature, fixture=path, gpu_layers=1,
                     minimum_nll_gain=0, seed=1)
    example = {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]}
    path.write_text(json.dumps(example))
    result = cli._evaluate(args)
    assert result["valid_targets"] == 2 and result["candidate_mean_nll"] == 3
    path.write_text(json.dumps(example) + "\n" + json.dumps(dict(example, group=0)))
    assert cli._evaluate(args)["groups"] == 2
    for labels in (None, [], [-100]*4, [1, 2, 3, 5]):
        path.write_text(json.dumps(dict(example, labels=labels)))
        with pytest.raises(ValueError):
            cli._evaluate(args)


def test_legacy_direct_checkpoint_and_unsupported_state(miniature, tmp_path):
    from safetensors.torch import save_file
    from bonsai_trainer.persistence import checkpoint_metadata

    model = _direct_model(miniature)
    metadata = checkpoint_metadata(model)
    assert not {"lora_rank", "lora_alpha", "lora_dropout", "nb_lora"} & metadata.keys()

    def save(**fields):
        save_file(model.state_dict(), tmp_path / "model.safetensors",
                  metadata={"bonsai": json.dumps(metadata | fields)})

    save(lora_rank=0, lora_alpha=None, lora_dropout=0.0)
    restored = BonsaiForCausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    for legacy in ({"lora_rank": 4}, {"nb_lora": {}}):
        save(**legacy)
        with pytest.raises(ValueError, match="direct PTQ1_0"):
            BonsaiForCausalLM.from_pretrained(tmp_path)
