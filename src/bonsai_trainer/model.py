"""Hugging Face model and exact GGUF name-to-operator manifest."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import GenerationConfig, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from . import tokenizer as tokenizer_module
from .gguf import F32, PTQ1_0, Q4_0, GGUF
from .graph import Block, rms
from .weights import LoRA, PackedWeight

_PRECISIONS = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class BonsaiConfig(PretrainedConfig):
    model_type = "bonsai_ptq1"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs):
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)
        self.use_cache = False
        self.is_decoder = True


@dataclass(frozen=True)
class Shape:
    layers: int
    draft: int
    interval: int
    hidden: int
    ffn: int
    heads: int
    kv_heads: int
    head_dim: int
    key_heads: int
    key_dim: int
    value_heads: int
    inner: int
    conv: int
    eps: float
    vocab: int
    context: int
    rope_dim: int
    rope_base: float
    block_size: int
    gdn_grouped: bool
    scan_chunk: int

    @classmethod
    def read(cls, meta, scan_chunk):
        if meta.get("general.architecture") != "qwen35" or meta.get("general.file_type") != PTQ1_0:
            raise ValueError("Expected Prism PTQ1_0 qwen35")
        q = {key.removeprefix("qwen35."): value for key, value in meta.items() if key.startswith("qwen35.")}
        h = {key.removeprefix("prism.hadamard."): value for key, value in meta.items()
             if key.startswith("prism.hadamard.")}
        if (h["version"], h["transform"], h["axis"], h["sign_mode"]) != (
            1, "normalized-sylvester-walsh-hadamard", "input-last-dimension", "explicit"
        ):
            raise ValueError("Unsupported Hadamard metadata")
        draft = q["nextn_predict_layers"]
        s = cls(q["block_count"] - draft, draft, q["full_attention_interval"],
                q["embedding_length"], q["feed_forward_length"], q["attention.head_count"],
                q["attention.head_count_kv"], q["attention.key_length"], q["ssm.group_count"],
                q["ssm.state_size"], q["ssm.time_step_rank"], q["ssm.inner_size"], q["ssm.conv_kernel"],
                q["attention.layer_norm_rms_epsilon"], len(meta["tokenizer.ggml.tokens"]),
                q["context_length"], q["rope.dimension_count"], q["rope.freq_base"],
                h["block_size"], h["gdn_v_grouped"], scan_chunk)
        ints = [getattr(s, name) for name in (
            "layers", "interval", "hidden", "ffn", "heads", "kv_heads", "head_dim", "key_heads",
            "key_dim", "value_heads", "inner", "conv", "vocab", "context", "rope_dim",
            "block_size", "scan_chunk",
        )]
        if any(type(n) is not int or n <= 0 for n in ints):
            raise ValueError("Invalid qwen35 dimensions")
        sections = q["rope.dimension_sections"]
        if (draft != 1 or q["attention.value_length"] != s.head_dim or s.heads % s.kv_heads
                or s.value_heads % s.key_heads or s.inner != s.value_heads * s.key_dim
                or s.rope_dim % 2 or s.rope_dim > s.head_dim or len(sections) != 4
                or sections[-1] != 0 or sum(sections) != s.rope_dim // 2
                or not (0 < s.eps < 1 and 1 < s.rope_base < float("inf"))
                or s.block_size & (s.block_size - 1) or type(s.gdn_grouped) is not bool):
            raise ValueError("Unsupported qwen35 geometry")
        optional = {"attention.recurrent_layers", "attention.scale"}
        if optional.intersection(q):
            raise ValueError("Unsupported qwen35 attention overrides")
        return s


class BonsaiForCausalLM(PreTrainedModel):
    config_class = BonsaiConfig
    supports_gradient_checkpointing = True
    accepts_loss_kwargs = True

    def __init__(self, source, *, trainable=(), train_codes=None, train_scales=None,
                 lora_rank=0, lora_alpha=None, lora_dropout=0.0,
                 precision="bfloat16", tile_rows=8192, resident=True, scan_chunk=32):
        if precision not in _PRECISIONS or type(tile_rows) is not int or tile_rows < 1:
            raise ValueError("Invalid compute precision or tile size")
        source = source if isinstance(source, GGUF) else GGUF(source)
        s = Shape.read(source.meta, scan_chunk)
        tmeta = source.meta
        config = BonsaiConfig(
            name_or_path="bonsai_ptq1",
            dtype=torch.float32,
            vocab_size=s.vocab, hidden_size=s.hidden, intermediate_size=s.ffn, num_hidden_layers=s.layers,
            num_attention_heads=s.heads, num_key_value_heads=s.kv_heads, max_position_embeddings=s.context,
            bos_token_id=tmeta["tokenizer.ggml.bos_token_id"], eos_token_id=tmeta["tokenizer.ggml.eos_token_id"],
            pad_token_id=tmeta["tokenizer.ggml.padding_token_id"],
        )
        super().__init__(config)
        # SFTTrainer synchronizes tokenizer IDs here even for training-only models.
        self.generation_config = GenerationConfig.from_model_config(config)
        self.source = source
        self.spec = s
        if isinstance(trainable, str):
            trainable = (trainable,)
        self.trainable_names = tuple(sorted(set(trainable)))
        if type(lora_rank) is not int or lora_rank < 0:
            raise ValueError("lora_rank must be a nonnegative integer")
        if lora_rank:
            if not self.trainable_names or "token_embd.weight" in self.trainable_names:
                raise ValueError("Select one or more non-embedding PTQ1_0 projections for LoRA")
            if train_codes or train_scales:
                raise ValueError("LoRA requires frozen codes and scales")
            if lora_alpha is None:
                lora_alpha = lora_rank
            if not math.isfinite(lora_alpha) or lora_alpha <= 0 or not 0 <= lora_dropout < 1:
                raise ValueError("LoRA requires positive finite alpha and dropout in [0, 1)")
        elif lora_alpha is not None or lora_dropout:
            raise ValueError("Set lora_rank to enable LoRA")
        self.nb_lora = None
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        train_codes = not lora_rank if train_codes is None else train_codes
        train_scales = not lora_rank if train_scales is None else train_scales
        self.train_codes = train_codes
        self.train_scales = train_scales
        self.precision = precision
        self.tile_rows = tile_rows
        self.resident = resident
        self.gradient_checkpointing = False
        if self.trainable_names and not (train_codes or train_scales or lora_rank):
            raise ValueError("Select at least one kind of master to train")

        prefix = "prism.hadamard."
        forward = tmeta[prefix + "weight_names"]
        inverse = tmeta[prefix + "inverse_weight_names"]
        all_packed = {t.name for t in source.tensors.values() if t.kind == PTQ1_0}
        if (inverse != ["token_embd.weight"] or set(forward) | set(inverse) != all_packed
                or len(forward) + len(inverse) != len(all_packed)
                or set(self.trainable_names) - all_packed):
            raise ValueError("Invalid rotation manifest or non-PTQ1_0 trainable name")
        widths, values = tmeta[prefix + "sign_widths"], tmeta[prefix + "sign_values"]
        if (set(widths) != {source.tensors[name].dims[0] for name in all_packed}
                or len(widths) != len(set(widths)) or len(values) != sum(widths)
                or any(w <= 0 or w % s.block_size for w in widths) or set(values) - {-1, 1}):
            raise ValueError("Invalid explicit Hadamard signs")
        signs = dict(zip(widths, torch.tensor(values, dtype=torch.float32).split(widths)))
        consumed = set()
        selected = {}

        def descriptor(name, shape, kind):
            t = source.tensors.get(name)
            if t is None or t.shape != shape or t.kind != kind:
                raise ValueError(f"Missing or mismatched {name}, expected type {kind} and shape {shape}")
            consumed.add(name)
            return t

        def packed(name, shape):
            t = descriptor(name, shape, PTQ1_0)
            chosen = name in self.trainable_names
            layer = PackedWeight(
                source, t, signs[t.dims[0]], s.block_size, train_codes=chosen and train_codes,
                train_scales=chosen and train_scales, compute_dtype=_PRECISIONS[precision], tile_rows=tile_rows,
                resident=resident, embedding=name == inverse[0],
            )
            if chosen:
                if lora_rank:
                    layer.lora = LoRA(layer.width, layer.rows, lora_rank, lora_alpha, lora_dropout)
                selected[name] = layer
            return layer

        def plain(name, shape):
            return torch.from_numpy(source.f32(descriptor(name, shape, F32)).copy())

        self.embed_tokens = packed("token_embd.weight", (s.vocab, s.hidden))
        self.lm_head = packed("output.weight", (s.vocab, s.hidden))
        self.register_buffer("final_norm", plain("output_norm.weight", (s.hidden,)), persistent=False)
        self.register_buffer("rope_freq", s.rope_base ** (-torch.arange(0, s.rope_dim, 2, dtype=torch.float32) / s.rope_dim),
                             persistent=False)
        self.layers = nn.ModuleList()
        for i in range(s.layers):
            prefix = f"blk.{i}."
            self.layers.append(Block(
                s, i, lambda name, shape: packed(prefix + name, shape),
                lambda name, shape: plain(prefix + name, shape),
            ))
        draft = f"blk.{s.layers}."
        for name, shape in {
            "attn_q": (s.heads * s.head_dim * 2, s.hidden),
            "attn_k": (s.kv_heads * s.head_dim, s.hidden),
            "attn_v": (s.kv_heads * s.head_dim, s.hidden),
            "attn_output": (s.hidden, s.heads * s.head_dim),
            "ffn_up": (s.ffn, s.hidden), "ffn_gate": (s.ffn, s.hidden),
            "ffn_down": (s.hidden, s.ffn), "nextn.eh_proj": (s.hidden, 2 * s.hidden),
        }.items():
            descriptor(draft + name + ".weight", shape, Q4_0)
        for name in ("attn_norm", "post_attention_norm", "nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm"):
            descriptor(draft + name + ".weight", (s.hidden,), F32)
        for name in ("attn_k_norm", "attn_q_norm"):
            descriptor(draft + name + ".weight", (s.head_dim,), F32)
        if consumed != set(source.tensors):
            raise ValueError(f"Unexpected tensors: {sorted(set(source.tensors) - consumed)}")
        self.selected = selected
        self._ddp_params_and_buffers_to_ignore = {
            *(name for name, _ in self.named_buffers()),
            *(name + ".packed" for name, m in self.named_modules() if isinstance(m, PackedWeight)),
        }

    @classmethod
    def from_ptq1_gguf(cls, path, *, device=None, **kwargs):
        model = cls(path, **kwargs)
        if device is not None:
            model.to(device)
        return model, tokenizer_module.from_gguf(model.source.meta, model.spec.context)

    def _apply(self, fn, recurse=True):
        probe = self.final_norm.new_empty(())
        if fn(probe).dtype != torch.float32:
            raise ValueError("Keep FP32 masters. Select projection precision when constructing the model.")
        return super()._apply(fn, recurse)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    @torch.no_grad()
    def last_token_residuals(self, input_ids, layers):
        """Post-block residuals for the final token of one unpadded text prompt."""
        layers = tuple(layers)
        if not layers or any(type(i) is not int or not 0 <= i < len(self.layers) for i in layers):
            raise ValueError("Expected zero-based decoder layer indices")
        if input_ids.ndim != 1 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one unpadded vector of token IDs")
        if not 0 < len(input_ids) <= self.spec.context:
            raise ValueError("Invalid prompt length")
        if (input_ids < 0).any() or (input_ids >= self.spec.vocab).any():
            raise ValueError("Token ID outside vocabulary")
        output = {}
        positions = torch.arange(len(input_ids), device=input_ids.device)
        with torch.autocast(input_ids.device.type, enabled=False):
            self._backbone(input_ids, positions, captures=output, layers=layers)
        return output

    def _backbone(self, ids, positions, *, batch=1, captures=None, layers=()):
        x = self.embed_tokens(ids)
        angles = positions.float()[:, None] * self.rope_freq
        stop = max(layers) if layers else len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, angles, batch, use_reentrant=False)
            else:
                x = layer(x, angles, batch)
            if captures is not None and i in layers:
                captures[i] = x[-1].clone()
            if i == stop:
                break
        return x

    def _batch_hidden(self, ids, mask, positions):
        """Move valid tokens to the left so both causal paths can ignore trailing padding."""
        batch, length = ids.shape
        lengths = mask.sum(1)
        steps = int(lengths.max())
        if steps == 0:
            return self.final_norm.new_zeros(batch, length, self.spec.hidden)
        col = torch.arange(length, device=ids.device)
        # Only left or right padding is supported. Empty rows have no active slots.
        offset = torch.where(mask[:, 0], 0, length - lengths)
        local = col - offset[:, None]
        if not torch.equal(mask, (local >= 0) & (local < lengths[:, None])):
            raise ValueError("Each example must use left or right padding")
        if (((ids < 0) | (ids >= self.spec.vocab)) & mask).any():
            raise ValueError("Token ID outside vocabulary")
        if positions is not None:
            if (((positions < 0) | (positions >= self.spec.context)) & mask).any():
                raise ValueError("Position outside context")
            if ((positions[:, 1:] <= positions[:, :-1]) & mask[:, 1:] & mask[:, :-1]).any():
                raise ValueError("Position resets require packed-sequence support")

        time = col[:steps]
        slots = (offset[:, None] + time).clamp_max(length - 1)
        padding = time >= lengths[:, None]
        tokens = ids.gather(1, slots).masked_fill(padding, 0)
        pos = (time.expand(batch, -1) if positions is None
               else positions.gather(1, slots).masked_fill(padding, 0))
        x = self._backbone(tokens.flatten(), pos.flatten(), batch=batch)
        x = x.view(batch, steps, -1)
        if steps == length and not padding.any():
            return x
        # Restore the caller's layout before applying the shifted label mask.
        return x.gather(1, local.clamp(0, steps - 1).unsqueeze(-1).expand(-1, -1, x.size(-1)))

    def _token_loss(self, hidden, targets):
        scores = self.lm_head(rms(hidden, self.final_norm, self.spec.eps))
        return F.cross_entropy(scores, targets, reduction="sum")

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, labels=None,
                use_cache=None, past_key_values=None, return_dict=None, inputs_embeds=None,
                output_attentions=None, output_hidden_states=None, num_items_in_batch=None,
                loss_chunk_size=None):
        """Run a padded microbatch with independent causal histories.

        Set loss_chunk_size to a positive token count for loss-only training.
        This skips unsupervised head projections and returns no logits.
        """
        if loss_chunk_size is not None and (
                type(loss_chunk_size) is not int or loss_chunk_size < 1 or labels is None):
            raise ValueError("loss_chunk_size requires labels and a positive integer")
        if use_cache or past_key_values is not None or inputs_embeds is not None:
            raise ValueError("Use token IDs and full sequences with use_cache=False")
        if output_attentions or output_hidden_states:
            raise ValueError("This model exposes logits and optional causal loss")
        if input_ids is None or input_ids.ndim != 2 or input_ids.dtype not in (torch.int64, torch.int32):
            raise ValueError("input_ids must be an integer [batch, sequence] tensor")
        batch, length = input_ids.shape
        if not batch or not (0 < length <= self.spec.context):
            raise ValueError("Invalid batch or context length")
        if any(t is not None and t.shape != input_ids.shape for t in (attention_mask, position_ids, labels)):
            raise ValueError("Masks, positions and labels must match input_ids")
        if position_ids is not None and position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("position_ids must be integer text positions")
        if labels is not None and labels.dtype != torch.long:
            raise ValueError("labels must be torch.long")
        if attention_mask is None:
            mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if not ((attention_mask == 0) | (attention_mask == 1)).all():
                raise ValueError("attention_mask must be binary")
            mask = attention_mask.bool()
        with torch.autocast(input_ids.device.type, enabled=False):
            hidden = self._batch_hidden(input_ids, mask, position_ids)
            logits = None
            if loss_chunk_size is None:
                if mask.all():
                    scores = self.lm_head(rms(hidden.flatten(0, 1), self.final_norm, self.spec.eps))
                    logits = scores.view(batch, length, -1)
                else:
                    logits = hidden.new_zeros(batch, length, self.spec.vocab)
                    if mask.any():
                        logits[mask] = self.lm_head(rms(hidden[mask], self.final_norm, self.spec.eps))
            loss = None
            if labels is not None:
                targets = labels[:, 1:].masked_fill(~(mask[:, 1:] & mask[:, :-1]), -100)
                valid = targets.ne(-100)
                if valid.any():
                    supervised = targets[valid]
                    if (supervised < 0).any() or (supervised >= self.spec.vocab).any():
                        raise ValueError("Label outside vocabulary (use -100 for ignored targets)")
                    if logits is not None:
                        loss = F.cross_entropy(logits[:, :-1][valid], supervised, reduction="sum")
                    else:
                        # Limit peak vocabulary storage during training. Recompute each
                        # chunk's scores in backward instead of retaining every softmax.
                        features = hidden[:, :-1][valid]
                        loss = features.new_zeros(())
                        for x, y in zip(features.split(loss_chunk_size), supervised.split(loss_chunk_size)):
                            if torch.is_grad_enabled():
                                loss = loss + checkpoint(self._token_loss, x, y, use_reentrant=False)
                            else:
                                loss = loss + self._token_loss(x, y)
                    count = supervised.numel()
                    if num_items_in_batch is not None:
                        count = torch.as_tensor(num_items_in_batch, device=hidden.device)
                        if count.numel() != 1 or not torch.isfinite(count) or count <= 0:
                            raise ValueError("Expected a positive token count for nonempty labels")
                        count = count.reshape(())
                    loss = loss / count
                else:
                    loss = (hidden if logits is None else logits).sum() * 0
                    if not loss.requires_grad:
                        for p in self.parameters():
                            if p.requires_grad:
                                loss = loss + p.view(-1)[0] * 0
        result = CausalLMOutputWithPast(loss=loss, logits=logits)
        return result if return_dict is not False else result.to_tuple()

    def save_pretrained(self, save_directory, state_dict=None, **kwargs):
        from .persistence import save_checkpoint
        save_checkpoint(self, save_directory, state_dict=state_dict)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, source=None, device=None, **kwargs):
        from .persistence import load_checkpoint
        return load_checkpoint(cls, Path(pretrained_model_name_or_path), source=source, device=device, **kwargs)

    @contextmanager
    def disable_adapter(self):
        """Temporarily bypass LoRA for reference inference."""
        if not self.lora_rank:
            raise ValueError("No LoRA adapter is attached")
        previous = [(m.lora, m.lora.enabled) for m in self.selected.values()]
        try:
            for adapter, _ in previous:
                adapter.enabled = False
            yield
        finally:
            for adapter, enabled in previous:
                adapter.enabled = enabled

    def export_lora_gguf(self, path, *, validate=None):
        from .persistence import export_lora
        return export_lora(self, path, validate=validate)

    def export_ptq1_gguf(self, path, *, validate=None):
        from .persistence import export
        return export(self, path, validate=validate)
