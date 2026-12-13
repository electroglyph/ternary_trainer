"""Opt-in full-model acceptance on the local CUDA device and Prism checkout."""

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import transformers
from torch.nn import functional as F

from bonsai_trainer import BonsaiForCausalLM, diagnostics, install_projection, parameter_groups
from bonsai_trainer.persistence import verify
from bonsai_trainer.runtime import Prism, compare_logits, sequence_nll

PROMPT = "The capital of France is Paris and the population"
NAME = "blk.0.ffn_down.weight"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prism", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    prism = Prism(args.prism, args.output)
    report = {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__, "prism": prism.commit, "seed": 1,
        "trainable": [NAME],
    }

    def save():
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def mark(key, value):
        report[key] = value
        print(key, value, flush=True)
        save()

    model, tokenizer = BonsaiForCausalLM.from_ptq1_gguf(
        args.source, device="cuda", trainable=[NAME], train_scales=False, precision="float32",
    )
    mark("source_sha256", model.source.digest())
    ids = tokenizer.encode(PROMPT)
    mark("evaluation_ids", ids)
    plain = "I'm in Paris. Ελληνικά Cafe\u0301 123\n🍀"
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Where is Paris?"}], tokenize=False, add_generation_prompt=True,
    )
    tool_chat = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "Find Paris."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "search", "arguments": {"query": "Paris"}}},
            ]},
            {"role": "tool", "content": "France"},
        ], tokenize=False, add_generation_prompt=True,
        tools=[{"type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}},
        }}}],
    )
    for text in (PROMPT, plain, chat, tool_chat):
        expected, actual = prism.tokenize(args.source, text), tokenizer.encode(text)
        assert actual == expected, (text, actual, expected)
    mark("tokenizer_parity", "plain, combining marks, chat and tool call")

    x = torch.tensor([ids], device="cuda")
    single = torch.tensor([ids[:1]], device="cuda")
    prism_base = prism.logits(args.source, ids, model.spec.vocab)
    scored = prism.token_nll(args.source, ids)
    expected_nll = F.cross_entropy(prism_base[:-1].double(), torch.tensor(ids[1:]), reduction="none")
    torch.testing.assert_close(torch.from_numpy(scored), expected_nll, rtol=1e-7, atol=1e-7)
    mark("native_nll_parity", "per-token NLL matches full logits")
    model.eval()
    with torch.no_grad():
        base = model(x, labels=x)
        base_one = model(single).logits[0].cpu()
        torch_close = model(x).logits
        torch.testing.assert_close(torch_close, base.logits, atol=0, rtol=0)
        small_ids = ids[:5]
        padded = torch.tensor([ids, [tokenizer.pad_token_id] * (len(ids) - 5) + small_ids], device="cuda")
        mask = torch.tensor([[1] * len(ids), [0] * (len(ids) - 5) + [1] * 5], device="cuda")
        batch_out = model(padded, attention_mask=mask, labels=padded)
        small_x = torch.tensor([small_ids], device="cuda")
        small_out = model(small_x, labels=small_x)
        torch.testing.assert_close(batch_out.logits[0], base.logits[0], atol=0, rtol=0)
        torch.testing.assert_close(batch_out.logits[1, -5:], small_out.logits[0], atol=0, rtol=0)
        targets = (len(ids) - 1, len(small_ids) - 1)
        torch.testing.assert_close(batch_out.loss, (base.loss * targets[0] + small_out.loss * targets[1]) / sum(targets))

    control = compare_logits(prism_base, base.logits[0].cpu())
    single_metrics = compare_logits(prism.logits(args.source, ids[:1], model.spec.vocab), base_one)
    mark("source_prism_parity", {"prompt": control, "single_token": single_metrics})
    threshold = {"mean_kl": max(0.0005, control["mean_kl"] * 4),
                 "max_absolute_error": max(0.25, control["max_absolute_error"] * 4)}
    assert control["mean_kl"] < 0.001 and control["top_token_agreement"] >= 0.85
    assert single_metrics["mean_kl"] < 0.001
    mark("trained_parity_limits", threshold)

    pristine = args.output / "zero_update.gguf"
    mark("zero_update_export", model.export_ptq1_gguf(pristine))
    assert report["zero_update_export"]["gguf_sha256"] == model.source.digest()
    pristine.unlink()

    model.train()
    weights = model.selected[NAME]
    optimizer = torch.optim.SGD(parameter_groups(model, shadow_lr=0.0))
    install_projection(optimizer, model)

    def step(m, opt, data):
        opt.zero_grad(set_to_none=True)
        loss = m(data, labels=data).loss
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True).item()
        assert grad > 0
        opt.step()
        return loss.item(), grad

    baseline = base.loss.item()
    auxiliary = model(x).logits
    aux_loss = F.softplus(auxiliary[:, :-1, 0] - auxiliary[:, :-1, 1]).mean()
    aux_loss.backward()
    aux_grad = weights.shadows.grad.norm().item()
    assert 0 < aux_grad < float("inf")
    mark("caller_defined_objective", {"loss": aux_loss.item(), "gradient_norm": aux_grad})
    del auxiliary, aux_loss
    _, control_grad = step(model, optimizer, x)
    with torch.no_grad():
        assert model(x, labels=x).loss.item() == baseline
    control_diagnostic = diagnostics(model)[NAME]
    assert control_diagnostic["trit_flips"] == control_diagnostic["changed_scales"] == 0
    mark("zero_lr_control", {"loss": baseline, "gradient_norm": control_grad, **control_diagnostic})
    del optimizer

    # Calibrate SGD so the strongest initial gradients can cross a boundary over four
    # steps while most shadows stay in the same bin. This is a fixed-batch test.
    cutoff = weights.shadows.grad.abs().flatten().topk(32768).values[-1].item()
    lr = 0.51 / (4 * cutoff)
    optimizer = torch.optim.SGD(parameter_groups(model, shadow_lr=lr), momentum=0.1)
    install_projection(optimizer, model)
    mark("optimizer", {"type": "SGD", "shadow_lr": lr, "initial_gradient_32768th": cutoff,
                       "momentum": 0.1, "max_grad_norm": 1.0})
    trace = []
    for i in range(4):
        t = time.monotonic()
        loss, grad = step(model, optimizer, x)
        trace.append({"update": i + 1, "loss": loss, "grad_before_clip": grad, "seconds": time.monotonic() - t})
        mark("training_steps", trace)
        if i == 2:
            model.save_pretrained(args.output / "checkpoint-3")
            torch.save(optimizer.state_dict(), args.output / "optimizer-3.pt")
    with torch.no_grad():
        trained = model(x, labels=x)
        trained_logits = trained.logits[0].cpu()
    mark("learning", {"before": baseline, "after": trained.loss.item(), **diagnostics(model)[NAME]})
    assert report["learning"]["trit_flips"] > 0 and report["learning"]["after"] < baseline - 0.0001
    assert report["learning"]["changed_scales"] == 0
    checkpoint = args.output / "checkpoint"
    model.save_pretrained(checkpoint)
    expected_u = weights.shadows.detach().cpu()
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, optimizer, weights, base, trained, batch_out, small_out, torch_close
    torch.cuda.empty_cache()
    resumed = BonsaiForCausalLM.from_pretrained(args.output / "checkpoint-3", device="cuda")
    opt = torch.optim.SGD(parameter_groups(resumed, shadow_lr=lr), momentum=0.1)
    opt.load_state_dict(torch.load(args.output / "optimizer-3.pt", map_location="cpu", weights_only=True))
    install_projection(opt, resumed)
    step(resumed, opt, x)
    torch.testing.assert_close(resumed.selected[NAME].shadows.cpu(), expected_u, atol=0, rtol=0)
    mark("resume", "optimizer and FP32 masters bit-exact at step 4")
    peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)

    candidate = args.output / "trained.gguf"

    def deploy(temp):
        logits = prism.logits(temp, ids, resumed.spec.vocab)
        metric = compare_logits(logits, trained_logits)
        assert all(metric[k] <= limit for k, limit in threshold.items()), metric
        return {"parity": metric, "fixture_nll": sequence_nll(logits, ids) / (len(ids) - 1)}

    mark("export", resumed.export_ptq1_gguf(candidate, validate=deploy))
    mark("baseline_prism_fixture_nll", sequence_nll(prism_base, ids) / (len(ids) - 1))
    del resumed, opt, expected_u
    torch.cuda.empty_cache()
    reimported = BonsaiForCausalLM(candidate, precision="float32").to("cuda").eval()
    with torch.no_grad():
        torch.testing.assert_close(reimported(x).logits[0].cpu(), trained_logits, atol=0, rtol=0)
    del reimported
    torch.cuda.empty_cache()
    mark("checkpoint_to_gguf_reimport", "bit-exact logits")

    import sys
    sys.path.insert(0, str(args.prism / "gguf-py"))
    from gguf import GGUFReader
    for path in (args.source, candidate):
        parsed = GGUFReader(path)
        assert len(parsed.tensors) == 866
        from bonsai_trainer.gguf import GGUF
        ours = GGUF(path)
        for t in parsed.tensors:
            expected = ours.tensors[t.name]
            assert (tuple(t.shape), t.data_offset, t.n_bytes, int(t.tensor_type)) == (
                expected.dims, expected.offset, expected.nbytes, expected.kind,
            )
        del parsed, ours
    mark("independent_prism_reader", "866 matching descriptors in source and candidate")
    mark("cuda_peak_allocated_gib", max(peak, torch.cuda.max_memory_allocated() / 2**30))

    # These are test-only disposable outputs.
    model = BonsaiForCausalLM.from_pretrained(checkpoint)
    corrupt = args.output / "corrupt.gguf"
    shutil.copyfile(candidate, corrupt)
    try:
        tensor = model.selected[NAME].tensor
        sign_offset = model.source.data.find(b"prism.hadamard.sign_values")
        assert sign_offset > 0
        sign_offset += len(b"prism.hadamard.sign_values") + 16
        scale_offset = tensor.offset + 26
        for offset, message in ((sign_offset, "Immutable bytes"), (scale_offset, "scale bits")):
            with corrupt.open("r+b") as f:
                f.seek(offset)
                old = f.read(1)
                f.seek(offset)
                f.write(bytes([old[0] ^ 1]))
            try:
                verify(model, corrupt)
            except ValueError as exc:
                assert message in str(exc), str(exc)
            else:
                raise AssertionError(f"accepted corruption at {offset}")
            with corrupt.open("r+b") as f:
                f.seek(offset)
                f.write(old)
        with corrupt.open("r+b") as f:
            f.truncate(len(model.source.data) - 128)
        try:
            verify(model, corrupt)
        except ValueError as exc:
            assert "truncated" in str(exc) or "length" in str(exc), str(exc)
        else:
            raise AssertionError("accepted truncation")
    finally:
        corrupt.unlink(missing_ok=True)
    mark("corruption_checks", "rejected modified sign, wrong scale and truncated file")
    mark("mtp_baseline", prism.draft(args.source, PROMPT))
    mark("mtp_export", prism.draft(candidate, PROMPT))
    mark("passed", True)


if __name__ == "__main__":
    main()
