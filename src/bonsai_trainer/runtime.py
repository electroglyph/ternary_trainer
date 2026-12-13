"""Independent Prism runtime probes and paired logit metrics."""

import json
import os
import socket
import time
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch.nn import functional as F


class Prism:
    def __init__(self, checkout, directory, *, gpu_layers=999, build_bin=None):
        checkout = Path(checkout).resolve()
        self.bin_dir = Path(build_bin).resolve() if build_bin else checkout / "build" / "bin"
        self.executable = Path(directory).resolve() / "bonsai-prism-probe"
        self.gpu_layers = gpu_layers
        self.commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                              text=True).strip()
        cpp = Path(__file__).parent / "native" / "prism_probe.cpp"
        self._run([
            os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp),
            "-I", str(checkout / "include"), "-I", str(checkout / "ggml" / "include"),
            "-L", str(self.bin_dir), f"-Wl,-rpath,{self.bin_dir}", "-lllama", "-o", str(self.executable),
        ])

    @staticmethod
    def _run(command, *, stdin=None):
        out = subprocess.run(command, input=stdin, capture_output=True, text=True, check=False)
        if out.returncode:
            raise RuntimeError(f"{command[0]} exited {out.returncode}\n{out.stderr[-10000:]}")
        return out

    def tokenize(self, path, text):
        output = self._run([str(self.executable), str(path), "0", "tokenize", text]).stdout
        return [int(x) for x in output.split()]

    def _predict(self, path, token_ids, adapter, mode):
        if not 0 < len(token_ids) <= 262144:
            raise ValueError("Expected a nonempty sequence of token IDs")
        with TemporaryDirectory() as directory:
            out = Path(directory) / "predictions"
            self._run([str(self.executable), str(path), str(self.gpu_layers), str(out),
                       *(["--lora", str(adapter)] if adapter else []), mode],
                      stdin=" ".join(map(str, token_ids)))
            values = np.fromfile(out, dtype="<f4" if mode == "logits" else "<f8")
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite deployment predictions")
            return values

    def logits(self, path, token_ids, vocab, *, adapter=None):
        values = self._predict(path, token_ids, adapter, "logits")
        return torch.from_numpy(values.reshape(len(token_ids), vocab))

    def token_nll(self, path, token_ids, *, adapter=None):
        """Score adjacent tokens without materializing sequence-by-vocabulary logits."""
        if len(token_ids) < 2:
            raise ValueError("Expected at least two evaluation tokens")
        return self._predict(path, token_ids, adapter, "nll").reshape(len(token_ids) - 1)

    def draft(self, path, prompt, *, generated=8, adapter=None):
        """One local, non-streaming MTP request with server-reported counters."""
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}"
        command = [
            str(self.bin_dir / "llama-server"), "-m", str(path), "-ngl", str(self.gpu_layers),
            "-c", "256", "-np", "1", "--check-tensors",
            "--host", "127.0.0.1", "--port", str(port), "--spec-type", "draft-mtp",
        ]
        if adapter:
            command.extend(["--lora", str(adapter)])
        with TemporaryFile(mode="w+t") as log:
            with subprocess.Popen(command, stdout=log, stderr=log) as process:
                try:
                    deadline = time.monotonic() + 90
                    while time.monotonic() < deadline and process.poll() is None:
                        try:
                            with urlopen(endpoint + "/health", timeout=2) as health:
                                if health.status == 200:
                                    break
                        except URLError:
                            time.sleep(0.15)
                    else:
                        log.seek(0)
                        raise RuntimeError(f"Prism server failed to start\n{log.read()[-10000:]}")
                    payload = json.dumps({
                        "prompt": prompt, "n_predict": generated, "seed": 1,
                        "temperature": 0, "stream": False, "cache_prompt": False,
                    }).encode()
                    request = Request(endpoint + "/completion", payload, {"Content-Type": "application/json"})
                    with urlopen(request, timeout=90) as response:
                        output = json.load(response)
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            process.kill()
        timing = output["timings"]
        counts = {key: timing.get(key, 0) for key in ("predicted_n", "draft_n", "draft_n_accepted")}
        if not (counts["predicted_n"] > 0 and counts["draft_n"] > 0
                and 0 <= counts["draft_n_accepted"] <= counts["draft_n"]):
            raise RuntimeError(f"Prism did not report a successful MTP run: {counts}")
        return {**counts, "content": output["content"],
                "acceptance_rate": counts["draft_n_accepted"] / counts["draft_n"]}


def compare_logits(reference, candidate):
    if reference.shape != candidate.shape or not reference.numel():
        raise ValueError("Expected matching nonempty logit shapes")
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("Nonfinite logits cannot be used for parity verification")
    a, b = F.log_softmax(reference.double(), -1), F.log_softmax(candidate.double(), -1)
    return {
        "mean_kl": (a.exp() * (a - b)).sum(-1).mean().item(),
        "top_token_agreement": (a.argmax(-1) == b.argmax(-1)).double().mean().item(),
        "max_absolute_error": (reference - candidate).abs().max().item(),
        "rms_logit_error": (reference - candidate).square().mean().sqrt().item(),
    }


def sequence_nll(logits, ids):
    if len(ids) < 2:
        raise ValueError("Expected at least two evaluation tokens")
    return F.cross_entropy(logits[:-1].double(), torch.as_tensor(ids[1:]), reduction="sum").item()
