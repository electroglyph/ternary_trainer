"""Differentiable text backbone in Prism file coordinates."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .gguf import TQ1_0


def normalize_recurrent(block, x):
    eps = block.spec.eps
    # The TQ1_0 reference graph uses RMSNorm(eps / width) / sqrt(width).
    if getattr(getattr(block.qkv, "tensor", None), "kind", None) == TQ1_0:
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)
    return F.normalize(x, dim=-1, eps=eps)


def rms(x, weight, eps):
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * weight


def tiled_to_grouped(x, key_heads):
    tokens, value_heads, width = x.shape
    return x.reshape(tokens, value_heads // key_heads, key_heads, width).transpose(1, 2).flatten(1)


def delta_scan(q, k, v, decay, beta, state):
    """state[head, value, key] and one output per token."""
    outputs = []
    for qt, kt, vt, gt, bt in zip(q, k, v, decay, beta):
        decayed = state * gt[:, None, None]
        prediction = torch.bmm(decayed, kt.unsqueeze(-1)).squeeze(-1)
        delta = (vt - prediction) * bt.unsqueeze(-1)
        state = decayed + delta.unsqueeze(-1) * kt.unsqueeze(-2)
        outputs.append(torch.bmm(state, qt.unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs) * (q.shape[-1] ** -0.5), state


def rope(x, angles):
    # All three MRoPE axes use the same position for text-only sequences.
    n = angles.shape[-1]
    lo, hi = x[..., :n], x[..., n:2*n]
    cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
    return torch.cat((lo * cos - hi * sin, hi * cos + lo * sin, x[..., 2*n:]), -1)


class Block(nn.Module):
    def __init__(self, spec, index, packed, plain):
        super().__init__()
        self.spec = spec
        self.full = (index + 1) % spec.interval == 0
        hidden, ffn = spec.hidden, spec.ffn
        self.ffn_gate = packed("ffn_gate.weight", (ffn, hidden))
        self.ffn_up = packed("ffn_up.weight", (ffn, hidden))
        self.ffn_down = packed("ffn_down.weight", (hidden, ffn))
        for attr in ("attn_norm", "post_attention_norm"):
            self.register_buffer(attr, plain(attr + ".weight", (hidden,)), persistent=False)
        if self.full:
            head, heads, kv = spec.head_dim, spec.heads, spec.kv_heads
            self.q = packed("attn_q.weight", (heads * head * 2, hidden))
            self.k = packed("attn_k.weight", (kv * head, hidden))
            self.v = packed("attn_v.weight", (kv * head, hidden))
            self.attn_output = packed("attn_output.weight", (hidden, heads * head))
            self.register_buffer("q_norm", plain("attn_q_norm.weight", (head,)), persistent=False)
            self.register_buffer("k_norm", plain("attn_k_norm.weight", (head,)), persistent=False)
        else:
            inner, channels = spec.inner, spec.inner + 2 * spec.key_dim * spec.key_heads
            self.qkv = packed("attn_qkv.weight", (channels, hidden))
            self.z = packed("attn_gate.weight", (inner, hidden))
            self.ssm_out = packed("ssm_out.weight", (hidden, inner))
            f32_names = {
                "alpha": ("ssm_alpha.weight", (spec.value_heads, hidden)),
                "beta": ("ssm_beta.weight", (spec.value_heads, hidden)),
                "conv": ("ssm_conv1d.weight", (channels, spec.conv)),
                "decay": ("ssm_a", (spec.value_heads,)),
                "dt": ("ssm_dt.bias", (spec.value_heads,)),
                "ssm_norm": ("ssm_norm.weight", (inner // spec.value_heads,)),
            }
            for attr, (name, shape) in f32_names.items():
                self.register_buffer(attr, plain(name, shape), persistent=False)

    def full_attention(self, x, angles, batch):
        s = self.spec
        rotated = self.q.rotate(x)
        q, gate = self.q(rotated, rotated=True).reshape(-1, s.heads, 2 * s.head_dim).chunk(2, -1)
        k = self.k(rotated, rotated=True).reshape(-1, s.kv_heads, s.head_dim)
        v = self.v(rotated, rotated=True).reshape_as(k)
        q = rope(rms(q, self.q_norm, s.eps), angles)
        k = rope(rms(k, self.k_norm, s.eps), angles)
        repeat = s.heads // s.kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)

        # Projections share the flat token axis. Attention must see separate sequences.
        def heads_first(t):
            return t.reshape(batch, -1, s.heads, s.head_dim).transpose(1, 2)

        result = F.scaled_dot_product_attention(
            heads_first(q), heads_first(k), heads_first(v), is_causal=True,
        ).transpose(1, 2).reshape_as(q)
        return self.attn_output((result * gate.sigmoid()).flatten(1))

    def linear_attention(self, x, batch):
        s = self.spec
        rotated = self.qkv.rotate(x)
        raw = self.qkv(rotated, rotated=True)
        z = self.z(rotated, rotated=True).reshape(len(x), s.value_heads, -1)
        beta = F.linear(x, self.beta).sigmoid()
        decay = (F.softplus(F.linear(x, self.alpha) + self.dt) * self.decay).exp()
        steps = len(x) // batch
        raw = raw.reshape(batch, steps, -1)
        windows = F.pad(raw, (0, 0, s.conv - 1, 0)).unfold(1, s.conv, 1)
        conv = F.silu((windows * self.conv).sum(-1)).flatten(0, 1)
        q, k, v = conv.split((s.key_heads * s.key_dim, s.key_heads * s.key_dim, s.inner), -1)
        repeat = s.value_heads // s.key_heads

        def normalize(y):
            y = y.reshape(len(x), s.key_heads, s.key_dim)
            return normalize_recurrent(self, y).repeat(1, repeat, 1)

        q, k = normalize(q), normalize(k)
        v = v.reshape_as(z)

        # Advance all rows together. Each (row, head) owns a separate recurrent state.
        def time_major(t):
            return t.reshape(batch, steps, *t.shape[1:]).transpose(0, 1).flatten(1, 2)

        q, k, v, decay, beta = map(time_major, (q, k, v, decay, beta))
        state = x.new_zeros((batch * s.value_heads, v.shape[-1], s.key_dim))
        results = []
        for start in range(0, steps, s.scan_chunk):
            sl = slice(start, start + s.scan_chunk)
            args = (q[sl], k[sl], v[sl], decay[sl], beta[sl], state)
            if steps > s.scan_chunk and torch.is_grad_enabled() and q.requires_grad:
                values, state = checkpoint(delta_scan, *args, use_reentrant=False)
            else:
                values, state = delta_scan(*args)
            results.append(values)
        values = torch.cat(results).reshape(steps, batch, s.value_heads, -1)
        gated = rms(values.transpose(0, 1).reshape_as(z), self.ssm_norm, s.eps) * F.silu(z)
        folded = tiled_to_grouped(gated, s.key_heads) if s.gdn_grouped else gated.flatten(1)
        return self.ssm_out(folded)

    def forward(self, x, angles, batch=1):
        h = rms(x, self.attn_norm, self.spec.eps)
        x = x + (self.full_attention(h, angles, batch) if self.full else self.linear_attention(h, batch))
        h = rms(x, self.post_attention_norm, self.spec.eps)
        rotated = self.ffn_up.rotate(h)
        return x + self.ffn_down(
            F.silu(self.ffn_gate(rotated, rotated=True))
            * self.ffn_up(rotated, rotated=True)
        )
