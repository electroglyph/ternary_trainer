"""Inspect, calibrate and verify PTQ1_0 exports without choosing a trainer."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .gguf import GGUF, PTQ1_0
from .model import BonsaiForCausalLM
from .nb_lora import calibrate_nb_lora, nb_lora_residual_energy
from .persistence import verify
from .runtime import Prism, compare_logits, sequence_nll
from .training import diagnostics, source_scale_median


def _prism(args, directory):
    return Prism(args.prism, directory, gpu_layers=args.gpu_layers, build_bin=args.prism_bin)


def _token_ids(args, model):
    from .tokenizer import from_gguf
    tok = from_gguf(model.source.meta, model.spec.context)
    ids = tok.encode(args.prompt)
    if len(ids) < 2:
        raise ValueError("Use a runtime prompt that encodes to at least two tokens")
    return ids


def _inspect(args):
    source = GGUF(args.source)
    counts = Counter(t.kind for t in source.tensors.values())
    return {
        "bytes": len(source.data), "sha256": source.digest(), "tensor_types": counts,
        "packed": [
            {"name": t.name, "shape": t.shape, "trainable_elements": t.shape[0] * t.shape[1],
             "shadow_adamw_bytes": t.shape[0] * t.shape[1] * 16}
            for t in source.tensors.values() if t.kind == PTQ1_0 and
            (args.tensor is None or t.name in args.tensor)
        ],
    }


def _anchors(path):
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            if line.strip():
                yield json.loads(line)


def _calibrate(args):
    model = BonsaiForCausalLM(args.source, trainable=args.tensor, lora_rank=args.rank,
                             lora_alpha=args.alpha, lora_dropout=args.dropout,
                             resident=not args.stream).to(args.device)
    report = calibrate_nb_lora(model, _anchors(args.anchors), energy=args.energy)
    result = {"source_sha256": model.source.digest(), "calibration": report}
    if args.validation:
        result["validation_residual_energy"] = nb_lora_residual_energy(model, _anchors(args.validation))
    model.save_pretrained(args.destination)
    return result


def _diagnose(args):
    m = BonsaiForCausalLM.from_pretrained(args.checkpoint, source=args.source)
    prev = BonsaiForCausalLM.from_pretrained(args.previous, source=args.source) if args.previous else None
    return {"source_sha256": m.source.digest(), "tensors": diagnostics(m, prev)}


def _export(args):
    model = BonsaiForCausalLM.from_pretrained(args.checkpoint, source=args.source)
    export = model.export_lora_gguf if model.lora_rank else model.export_ptq1_gguf
    if args.prism is None:
        return export(args.destination)
    with TemporaryDirectory() as directory:
        prism = _prism(args, directory)
        ids = _token_ids(args, model)

        def deploy(path):
            base, adapter = (model.source.path, path) if model.lora_rank else (path, None)
            logits = prism.logits(base, ids, model.spec.vocab, adapter=adapter)
            return {"commit": prism.commit, "gpu_layers": prism.gpu_layers, "ids": ids,
                    "finite_logit_rows": len(logits), "mtp": prism.draft(base, args.prompt, adapter=adapter) if args.mtp else None}

        return export(args.destination, validate=deploy)


def _verify(args):
    model = BonsaiForCausalLM.from_pretrained(args.checkpoint, source=args.source)
    report = verify(model, args.candidate)
    if args.prism is None:
        return report
    ids = _token_ids(args, model)
    with TemporaryDirectory() as directory:
        prism = _prism(args, directory)
        source_path = model.source.path
        targets = [(source_path, None), (source_path, args.candidate) if model.lora_rank else (args.candidate, None)]
        a, b = [prism.logits(path, ids, model.spec.vocab, adapter=adapter) for path, adapter in targets]
        report["runtime"] = {
            "commit": prism.commit, "gpu_layers": prism.gpu_layers, "prompt_token_ids": ids,
            "baseline_nll": sequence_nll(a, ids) / (len(ids) - 1),
            "candidate_nll": sequence_nll(b, ids) / (len(ids) - 1),
        }
        if args.mtp:
            report["runtime"]["mtp"] = [prism.draft(path, args.prompt, adapter=adapter) for path, adapter in targets]
        if args.torch_device is not None:
            x = torch.tensor([ids], device=args.torch_device)
            model.to(args.torch_device).eval()
            with torch.no_grad():
                expected = model(x).logits[0].cpu()
            precision, tile_rows, scan_chunk, vocab = model.precision, model.tile_rows, model.spec.scan_chunk, model.spec.vocab
            if model.lora_rank:
                # verify_lora already compared each exported factor to this checkpoint.
                actual = expected
                del model
            else:
                del model
                if x.is_cuda:
                    torch.cuda.empty_cache()
                imported = BonsaiForCausalLM(args.candidate, precision=precision, tile_rows=tile_rows,
                                             scan_chunk=scan_chunk).to(args.torch_device).eval()
                with torch.no_grad():
                    actual = imported(x).logits[0].cpu()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                report["runtime"]["same_torch_reimport_exact"] = True
                del imported
            report["runtime"]["candidate_prism_parity"] = compare_logits(b, actual)
            source = BonsaiForCausalLM(source_path, precision=precision, tile_rows=tile_rows,
                                       scan_chunk=scan_chunk)
            if x.is_cuda:
                torch.cuda.empty_cache()
            with torch.no_grad():
                base_torch = source.to(args.torch_device).eval()(x).logits[0].cpu()
            control = compare_logits(a, base_torch)
            report["runtime"]["baseline_prism_parity"] = control
            if a.shape[-1] != vocab:
                raise ValueError("Runtime vocabulary mismatch")
            metrics = report["runtime"]["candidate_prism_parity"]
            for key, default in (("mean_kl", 0.0005), ("max_absolute_error", 0.25)):
                limit = max(default, 4 * control[key])
                if metrics[key] > limit:
                    raise ValueError(f"Trained Prism parity {key} {metrics[key]:.6g} exceeds {limit:.6g}")
    return report


def _evaluate(args):
    path = args.fixture
    data = [json.loads(row) for row in path.read_text().splitlines() if row.strip()]
    if not data:
        raise ValueError("Evaluation fixture is empty")
    if not isfinite(args.minimum_nll_gain) or args.minimum_nll_gain < 0:
        raise ValueError("The declared minimum NLL gain must be nonnegative")
    source = GGUF(args.source)
    vocab = len(source.meta["tokenizer.ggml.tokens"])
    candidate = GGUF(args.candidate)
    targets = [(args.source, None)]
    if candidate.meta.get("adapter.type") == "lora":
        if candidate.meta.get("bonsai.source.sha256") != source.digest():
            raise ValueError("LoRA adapter source SHA-256 mismatch")
        targets.append((args.source, args.candidate))
    else:
        if candidate.meta.get("tokenizer.ggml.tokens") != source.meta["tokenizer.ggml.tokens"]:
            raise ValueError("Candidate token IDs do not match the reference vocabulary")
        targets.append((args.candidate, None))
    groups = {}
    examples = []
    with TemporaryDirectory() as directory:
        prism = _prism(args, directory)
        for i, row in enumerate(data):
            ids = row["input_ids"]
            if not isinstance(ids, list) or len(ids) < 2 or any(type(t) is not int or not 0 <= t < vocab for t in ids):
                raise ValueError(f"Invalid evaluation IDs in row {i + 1}")
            labels = row.get("labels", ids)
            if (not isinstance(labels, list) or len(labels) != len(ids)
                    or any(type(y) is not int or y not in (-100, x) for x, y in zip(ids, labels))):
                raise ValueError(f"Expected input IDs or -100 in labels at row {i + 1}")
            valid = np.asarray(labels[1:]) != -100
            if "attention_mask" in row and row["attention_mask"] != [1] * len(ids):
                raise ValueError("Remove padding before Prism evaluation")
            n = int(valid.sum())
            if not n:
                raise ValueError(f"No supervised targets at row {i + 1}")
            group = row.get("group", i)
            if type(group) not in (str, int):
                raise ValueError(f"Expected a string or integer group at row {i + 1}")
            # A default row index must never merge with an explicit numeric group.
            unit_key = ("group" in row, group)
            base, trained = [
                prism.token_nll(model, ids, adapter=adapter)[valid].sum().item()
                for model, adapter in targets
            ]
            examples.append({"group": group, "targets": n, "source_nll": base, "candidate_nll": trained})
            groups.setdefault(unit_key, np.zeros(3))
            groups[unit_key] += [base, trained, n]
        commit = prism.commit
    unit = np.stack(list(groups.values()))
    before, after, n = unit.sum(0)
    gain = (before - after) / n
    interval = None
    if len(unit) >= 2:
        rng = np.random.default_rng(args.seed)
        gains = []
        for _ in range(10000):
            a, b, count = unit[rng.integers(0, len(unit), size=len(unit))].sum(0)
            gains.append((a - b) / count)
        interval = np.quantile(gains, [0.025, 0.975]).tolist()
    return {
        "prism_commit": commit, "gpu_layers": args.gpu_layers, "seed": args.seed,
        "minimum_nll_gain": args.minimum_nll_gain, "valid_targets": int(n), "groups": len(unit),
        "source_mean_nll": before / n, "candidate_mean_nll": after / n,
        "source_perplexity": np.exp(before / n), "candidate_perplexity": np.exp(after / n),
        "nll_gain": gain, "bootstrap_95_interval": interval,
        "improvement_demonstrated": bool(interval and gain >= args.minimum_nll_gain and interval[0] > 0),
        "examples": examples,
    }


def _pilot(args):
    source = GGUF(args.source)
    return {
        "shadow_lr_bracket": [0.001, 0.003, 0.01], "initial_scale_lr_by_tensor": {
            name: 0.001 * source_scale_median(source, name) for name in args.tensor
        },
        "adamw_betas": [0.9, 0.99], "weight_decay": 0.0, "epsilon": 1e-8,
        "clip_global_norm": 1.0, "warmup_updates": 20, "pilot_updates_max": 1000,
        "pilot_sequence_length": 512, "target_predictions_per_update": 4096,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("--tensor", action="append")
    inspect.set_defaults(run=_inspect)

    nb = commands.add_parser("calibrate-nb-lora", help="Create a fresh constrained adapter checkpoint")
    nb.add_argument("source", type=Path)
    nb.add_argument("anchors", type=Path, help="JSONL with input_ids and reasoning_mask")
    nb.add_argument("destination", type=Path)
    nb.add_argument("--validation", type=Path, help="Held-out JSONL for residual energy diagnostics")
    nb.add_argument("--tensor", action="append", required=True)
    nb.add_argument("--device", default="cuda")
    nb.add_argument("--rank", type=int, default=16)
    nb.add_argument("--alpha", type=float, default=32)
    nb.add_argument("--dropout", type=float, default=0.)
    nb.add_argument("--energy", type=float, default=0.99)
    nb.add_argument("--stream", action="store_true", help="Stream frozen weights from CPU")
    nb.set_defaults(run=_calibrate)

    pilot = commands.add_parser("pilot-params", help="Resolve the proposed absolute scale LR from the source")
    pilot.add_argument("source", type=Path)
    pilot.add_argument("--tensor", action="append", required=True)
    pilot.set_defaults(run=_pilot)

    diag = commands.add_parser("diagnostics")
    diag.add_argument("checkpoint", type=Path)
    diag.add_argument("--source", type=Path)
    diag.add_argument("--previous", type=Path, help="Compare hard trits and shadow movement to an earlier checkpoint")
    diag.set_defaults(run=_diagnose)

    writer = commands.add_parser("export")
    reader = commands.add_parser("verify")
    evaluate = commands.add_parser("evaluate", help="Paired deployment NLL on disjoint fixture examples")
    for command in (writer, reader, evaluate):
        command.add_argument("--prism", type=Path, required=command is evaluate)
        command.add_argument("--prism-bin", type=Path)
        command.add_argument("--gpu-layers", type=int, default=999)
    for command in (writer, reader):
        command.add_argument("checkpoint", type=Path)
        command.add_argument("--source", type=Path)
        command.add_argument("--prompt", default="The capital of France is Paris")
        command.add_argument("--mtp", action="store_true")
    writer.add_argument("destination", type=Path)
    writer.set_defaults(run=_export)
    reader.add_argument("candidate", type=Path)
    reader.add_argument("--torch-device", choices=("cpu", "cuda"))
    reader.set_defaults(run=_verify)
    evaluate.add_argument("source", type=Path)
    evaluate.add_argument("candidate", type=Path)
    evaluate.add_argument("fixture", type=Path)
    evaluate.add_argument("--minimum-nll-gain", type=float, required=True)
    evaluate.add_argument("--seed", type=int, default=1)
    evaluate.set_defaults(run=_evaluate)
    args = p.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    if (getattr(args, "mtp", False) or getattr(args, "torch_device", None)) and not args.prism:
        p.error("Runtime verification requires --prism")
    print(json.dumps(args.run(args), indent=2))


if __name__ == "__main__":
    main()
