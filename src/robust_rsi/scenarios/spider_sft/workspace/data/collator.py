"""Causal target construction and truncation for variable-length training."""

from dataclasses import dataclass

from ..data.formatter import Example


IGNORE_INDEX = -100


@dataclass(frozen=True)
class Window:
    ids: list[int]
    labels: list[int]
    row_id: str
    first_response: int


def window(sample: Example, limit: int) -> Window:
    if sample.target_start <= 0 or sample.target_start >= len(sample.tokens):
        raise ValueError(f"Missing causal prompt or labeled response for {sample.row_id}")
    start = max(0, len(sample.tokens) - limit)
    if start >= sample.target_start:
        raise ValueError(f"Response fills the context in {sample.row_id}")
    tokens = sample.tokens[start:]
    boundary = sample.target_start - start
    labels = [IGNORE_INDEX] * boundary + tokens[boundary:]
    return Window(tokens, labels, sample.row_id, boundary)


def collate(examples, *, max_length, pad_id, multiple=1):
    import torch

    if multiple < 1:
        raise ValueError("Padding multiple must be positive")
    windows = [window(sample, max_length) for sample in examples]
    if not windows:
        raise ValueError("Cannot collate an empty batch")
    longest = max(len(batch.ids) for batch in windows)
    width = min(max_length, ((longest + multiple - 1) // multiple) * multiple)
    ids = torch.full((len(windows), width), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids, IGNORE_INDEX)
    for row, example in enumerate(windows):
        end = len(example.ids)
        ids[row, :end] = torch.tensor(example.ids)
        labels[row, :end] = torch.tensor(example.labels)
        attention[row, :end] = 1
    return {"input_ids": ids, "attention_mask": attention, "labels": labels}


def supervised_counts(batch):
    attention = batch["attention_mask"].bool()
    supervised = batch["labels"].ne(IGNORE_INDEX)
    if (supervised & ~attention).any():
        raise ValueError("Padding took part in response supervision")
    return {"input_tokens": int(attention.sum()), "supervised_tokens": int(supervised.sum())}


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}
