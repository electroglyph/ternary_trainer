"""Parallel causal rows must agree with separately evaluated, unpadded examples."""

import pytest
import torch

from bonsai_trainer import BonsaiForCausalLM, calibrate_nb_lora


def _batch():
    ids = torch.tensor([[1, 5, 2, 4, 6, 3, 7], [-1, -1, 9, 8, 6, 3, 2],
                        [8, 2, 3, -1, -1, -1, -1], [-1] * 7])
    mask = ids.ne(-1)
    positions = torch.tensor([[0, 2, 3, 6, 7, 8, 9], [-1, -1, 1, 2, 5, 6, 7],
                              [2, 3, 4, -1, -1, -1, -1], [-1] * 7])
    labels = ids.clone()
    labels[0, :3] = -100
    labels[1, 4] = -100
    return ids, mask, positions, labels


@pytest.mark.parametrize("chunk", [None, 2])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_parallel_nb_lora(miniature, chunk, checkpoint):
    torch.manual_seed(18)
    names = ["blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.1.attn_q.weight",
             "blk.1.ffn_down.weight", "output.weight"]
    model = BonsaiForCausalLM(miniature, trainable=names, lora_rank=3,
                             precision="float32", scan_chunk=2)
    calibrate_nb_lora(model, [dict(input_ids=[1, 2, 3], reasoning_mask=[0, 1, 1])])
    # Exercise both low-rank factors, including derivatives through the recurrent scan.
    with torch.no_grad():
        for layer in model.selected.values():
            layer.lora.b.weight.normal_(std=0.01)
    model.train()
    model.gradient_checkpointing = checkpoint
    ids, mask, positions, labels = _batch()
    params = [p for p in model.parameters() if p.requires_grad]
    calls = []
    hook = model.layers[0].qkv.register_forward_hook(lambda m, args, out: calls.append(out.size(0)))
    out = model(ids, attention_mask=mask, position_ids=positions, labels=labels,
                num_items_in_batch=17, loss_chunk_size=chunk)
    hook.remove()
    assert calls == [ids.numel()]
    if chunk:
        assert out.logits is None
    else:
        assert out.logits[~mask].count_nonzero() == 0
    grads = torch.autograd.grad(out.loss, params)

    total = 0
    for i in range(3):
        active = mask[i]
        one = model(ids[i, active][None], position_ids=positions[i, active][None],
                    labels=labels[i, active][None], num_items_in_batch=17)
        total = total + one.loss
        if chunk is None:
            torch.testing.assert_close(out.logits[i, active], one.logits[0])
    torch.testing.assert_close(out.loss, total)
    for grad, ref in zip(grads, torch.autograd.grad(total, params)):
        torch.testing.assert_close(grad, ref, rtol=2e-4, atol=1e-7)


def test_causal_row_isolation_and_padding(miniature):
    model = BonsaiForCausalLM(miniature, precision="float32")
    ids, mask, _, _ = _batch()
    # Padding on both sides of the batch as a whole, no row uses the full width.
    ids, mask = ids[1:], mask[1:]
    out = model(ids, attention_mask=mask).logits
    for i in (0, 1):
        torch.testing.assert_close(out[i, mask[i]], model(ids[i, mask[i]][None]).logits[0])
    ids[0, mask[0]] = 12
    changed = model(ids, attention_mask=mask).logits
    torch.testing.assert_close(changed[1:], out[1:], rtol=0, atol=0)
    assert not torch.equal(changed[0], out[0])
    assert changed[~mask].count_nonzero() == 0


def test_empty_chunked_and_invalid_batches(miniature):
    model = BonsaiForCausalLM(miniature, trainable="output.weight", lora_rank=2)
    ids = torch.tensor([[1, 2, 3], [3, 4, 5]])
    for mask in (torch.zeros_like(ids), torch.ones_like(ids)):
        out = model(ids, attention_mask=mask, labels=torch.full_like(ids, -100),
                    loss_chunk_size=1, num_items_in_batch=0)
        assert out.loss.item() == 0
        out.loss.backward()
    with pytest.raises(ValueError, match="loss_chunk_size"):
        model(ids, loss_chunk_size=1)
    with pytest.raises(ValueError, match="loss_chunk_size"):
        model(ids, labels=ids, loss_chunk_size=0)
    for row in ([1, 0, 1], [0, 1, 0]):
        with pytest.raises(ValueError, match="padding"):
            model(ids, attention_mask=torch.tensor([[1, 1, 1], row]))
    with pytest.raises(ValueError, match="resets"):
        model(ids, position_ids=torch.tensor([[0, 1, 2], [1, 3, 2]]))


def test_chunked_head_only_matches_full_scores(miniature):
    model = BonsaiForCausalLM(miniature, trainable="output.weight", lora_rank=4,
                             precision="float32")
    ids = torch.tensor([[2, 5, 1, 8], [6, 5, 7, 2]])
    labels = ids.clone()
    labels[:, :2] = -100
    weight = model.lm_head.lora.b.weight
    full = model(ids, labels=labels)
    expected, = torch.autograd.grad(full.loss, weight)
    calls = []
    hook = model.lm_head.register_forward_pre_hook(lambda m, args: calls.append(len(args[0])))
    loss, = model(ids, labels=labels, loss_chunk_size=3, return_dict=False)
    hook.remove()
    assert calls == [3, 1]
    actual, = torch.autograd.grad(loss, weight)
    torch.testing.assert_close(loss, full.loss)
    torch.testing.assert_close(actual, expected)
    assert actual.count_nonzero()
    with torch.no_grad():
        torch.testing.assert_close(model(ids, labels=labels, loss_chunk_size=1).loss, loss)
