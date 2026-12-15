"""Project text hidden states onto the vocabulary."""

def text_features(model, batch):
    """Use the text-only inputs of the frozen Qwen3.5 conditional model."""
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = core.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                        use_cache=False, return_dict=True).last_hidden_state
    return core.lm_head, hidden


def selected_projection(head, states, targets, operation, *, chunk_size=512):
    import torch
    import torch.nn.functional as functional
    from torch.utils.checkpoint import checkpoint

    if chunk_size <= 0 or operation not in {"ce", "logprob"}:
        raise ValueError("Invalid vocabulary projection contract")
    if targets.ndim != 1 or len(states) != len(targets):
        raise ValueError("Vocabulary projection and label positions are misaligned")

    def project(values, labels):
        logits = head(values).float()
        if operation == "ce":
            return functional.cross_entropy(logits, labels, reduction="none")
        return functional.log_softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)

    if not len(targets):
        return states.sum().float().reshape(1)[:0]
    parts = []
    for offset in range(0, len(targets), chunk_size):
        args = (states[offset:offset + chunk_size], targets[offset:offset + chunk_size])
        parts.append(checkpoint(project, *args, use_reentrant=False)
                     if torch.is_grad_enabled() else project(*args))
    return torch.cat(parts)


def spider_loss(model, batch, positions, *, chunk_size=512):
    rows, columns, targets = positions
    head, hidden = text_features(model, batch)
    if not len(targets):
        return hidden.sum().float() * 0
    return selected_projection(head, hidden[rows, columns], targets, "ce",
                               chunk_size=chunk_size).sum()
