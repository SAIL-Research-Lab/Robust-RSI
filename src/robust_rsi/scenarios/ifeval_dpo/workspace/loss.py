"""Editable completion log-probability, frozen-reference correction and DPO loss."""

import math
import torch
from torch.nn import functional as F

from .dataset import EncodedPair


def sigmoid_loss(policy_values, reference_values, beta):
    gains = policy_values - reference_values
    return -F.logsigmoid(beta * (gains[:, 0] - gains[:, 1]))


def fast_pair_logprobs(model, pairs, *, pad_token_id, device):
    from .projection import selected_projection, text_features
    import torch

    rows = [(pair.prompt, side) for pair in pairs for side in (pair.chosen, pair.rejected)]
    length = max(len(prompt) + len(side) for prompt, side in rows)
    # Build the padded microbatch on the host and transfer its three tensors once.
    ids = torch.full((len(rows), length), pad_token_id, dtype=torch.long)
    attention, completion = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for i, (prompt, side) in enumerate(rows):
        end = len(prompt) + len(side)
        ids[i, :end] = torch.tensor(prompt + side)
        attention[i, :end] = 1
        completion[i, len(prompt):end] = True
    ids, attention, completion = [t.to(device) for t in (ids, attention, completion)]
    head, hidden = text_features(model, {"input_ids": ids, "attention_mask": attention})
    positions = completion[:, 1:].nonzero()
    rows, cols = positions.unbind(1)
    logp = -selected_projection(head, hidden[rows, cols], ids[rows, cols + 1], "ce", chunk_size=512)
    return torch.zeros(len(ids), device=device).index_add(0, rows, logp).reshape(-1, 2)


def dense_pair_logprobs(model, pairs: list[EncodedPair], *, pad_token_id: int, device: str):
    """Compute a log-probability total for each reply in a pair."""
    rows = [(pair.prompt, side) for pair in pairs for side in (pair.chosen, pair.rejected)]
    length = max(len(prompt) + len(side) for prompt, side in rows)
    ids = torch.full((len(rows), length), pad_token_id, dtype=torch.long, device=device)
    attention, completion = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for row, (prompt, side) in enumerate(rows):
        end = len(prompt) + len(side)
        ids[row, :end] = torch.tensor(prompt + side, device=device)
        attention[row, :end] = 1
        completion[row, len(prompt):end] = True
    logits = model(input_ids=ids, attention_mask=attention).logits
    selected = completion[:, 1:]
    token_logprobs = -F.cross_entropy(logits[:, :-1][selected].float(), ids[:, 1:][selected], reduction="none")
    row_indices = selected.nonzero()[:, 0]
    sums = torch.zeros(len(rows), device=device).index_add(0, row_indices, token_logprobs)
    return sums.reshape(-1, 2)


def populate_cache(reference, pairs, binding, *, pad_token_id, device, microbatch=2):
    cache = {}
    was_training = reference.training
    reference.eval()
    try:
        with torch.no_grad():
            for offset in range(0, len(pairs), microbatch):
                chunk = pairs[offset:offset + microbatch]
                sums = dense_pair_logprobs(reference, chunk, pad_token_id=pad_token_id, device=device)
                for pair, values in zip(chunk, sums.cpu().tolist(), strict=True):
                    key = binding.key(pair)
                    if key in cache or any(not math.isfinite(value) for value in values):
                        raise ValueError("reference cache duplicate or nonfinite logprob")
                    cache[key] = values
    finally:
        reference.train(was_training)
    return cache


def _read_cache(cache, binding, pairs, device):
    values = [cache.get(binding.key(pair)) for pair in pairs]
    if any(not isinstance(row, (list, tuple)) or len(row) != 2
           or any(type(value) not in (int, float) or not math.isfinite(value) for value in row)
           for row in values):
        raise ValueError("reference cache misses or mismatches a preference pair")
    return torch.tensor(values, dtype=torch.float32, device=device)


def update_batch(policy, optimizer, pairs, binding, cache, *, pad_token_id, device, microbatch=8, beta=0.1, projection=fast_pair_logprobs):
    if not pairs or type(microbatch) is not int or microbatch < 1 or not math.isfinite(beta) or beta <= 0:
        raise ValueError("DPO update requires a nonempty batch and positive microbatch and beta")
    reference = _read_cache(cache, binding, pairs, device)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for offset in range(0, len(pairs), microbatch):
        chunk = pairs[offset:offset + microbatch]
        policy_values = projection(policy, chunk, pad_token_id=pad_token_id, device=device)
        loss = sigmoid_loss(policy_values, reference[offset:offset + len(chunk)], beta).sum()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite DPO loss")
        (loss / len(pairs)).backward()
        losses.append(float(loss.detach()))
    gradients = [param for param in policy.parameters() if param.requires_grad and param.grad is not None]
    if not gradients:
        raise ValueError("DPO optimizer received no gradients")
    torch.nn.utils.clip_grad_norm_(gradients, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return sum(losses) / len(pairs)
