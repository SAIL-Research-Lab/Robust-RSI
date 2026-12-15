"""Loss on the response tokens of a teacher-forced decoder sequence."""

from ..data.collator import IGNORE_INDEX


def targets(batch, pad_id=None):
    causal = batch["labels"][:, 1:].contiguous()
    visible = batch["attention_mask"][:, 1:].bool()
    return causal.masked_fill(~visible, IGNORE_INDEX)


def count_targets(batch, pad_id=None):
    return int(targets(batch, pad_id).ne(IGNORE_INDEX).sum())


def indexed_targets(batch, pad_id=None):
    labels = targets(batch, pad_id)
    rows, columns = labels.ne(IGNORE_INDEX).nonzero(as_tuple=True)
    return rows, columns, labels[rows, columns]


def summed_loss(logits, batch, pad_id=None):
    import torch.nn.functional as functional

    labels = targets(batch, pad_id)
    predictions = logits[:, :-1, :].contiguous()
    if tuple(predictions.shape[:2]) != tuple(labels.shape):
        raise ValueError("Prediction and response windows are misaligned")
    chosen = labels.ne(IGNORE_INDEX)
    predicted = predictions[chosen]
    if not labels[chosen].numel():
        return predicted.float().sum()
    return functional.cross_entropy(predicted.float(), labels[chosen], reduction="sum")
