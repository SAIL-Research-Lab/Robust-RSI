"""Chat formatting shared by supervised examples and inference."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    tokens: list[int]
    target_start: int
    row_id: str


def generation_prefix(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        return_dict=False, enable_thinking=False)


def training_example(tokenizer, row):
    prompt = generation_prefix(tokenizer, row["prompt"])
    response = tokenizer.encode(row["completion"], add_special_tokens=False)
    if not prompt or not response:
        raise ValueError("The question and supervised response must each contain tokens")
    if tokenizer.eos_token_id is None:
        raise ValueError("Training requires an explicit end-of-turn token")
    return Example(prompt + response + [tokenizer.eos_token_id], len(prompt), row["row_id"])
