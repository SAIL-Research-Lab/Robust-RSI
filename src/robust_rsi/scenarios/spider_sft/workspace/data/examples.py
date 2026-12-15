"""Prepare the records eligible for the training window."""

from ..data.formatter import training_example


def eligible_examples(tokenizer, rows, max_length):
    encoded = (training_example(tokenizer, row) for row in rows)
    examples = [example for example in encoded if len(example.tokens) <= max_length]
    if not examples:
        raise ValueError("No training examples fit the context window")
    return examples
