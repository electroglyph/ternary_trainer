"""Build the tokenizer exclusively from the GGUF tokenizer tables."""

from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

_QWEN35 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def from_gguf(meta, max_length):
    prefix = "tokenizer.ggml."
    if (meta[prefix + "model"], meta[prefix + "pre"], meta[prefix + "add_bos_token"]) != (
        "gpt2", "qwen35", False
    ):
        raise ValueError("Unsupported tokenizer profile")
    tokens = meta[prefix + "tokens"]
    types = meta[prefix + "token_type"]
    if len(types) != len(tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("Invalid tokenizer vocabulary")
    merges = [tuple(line.split(" ", 1)) for line in meta[prefix + "merges"]]
    backend = Tokenizer(BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=merges))
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(_QWEN35), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    backend.decoder = decoders.ByteLevel()
    for token, kind in zip(tokens, types):
        if kind in (3, 4):
            value = AddedToken(token, normalized=False, special=kind == 3)
            if kind == 3:
                backend.add_special_tokens([value])
            else:
                backend.add_tokens([value])
    ids = {name: meta[f"{prefix}{name}_token_id"] for name in ("bos", "eos", "padding")}
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=tokens[ids["bos"]], eos_token=tokens[ids["eos"]],
        pad_token=tokens[ids["padding"]], chat_template=meta["tokenizer.chat_template"],
        model_max_length=max_length, model_input_names=["input_ids", "attention_mask"],
        clean_up_tokenization_spaces=False,
    )
