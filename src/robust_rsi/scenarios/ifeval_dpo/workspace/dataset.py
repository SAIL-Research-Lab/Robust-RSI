"""Preference pair parsing and tokenization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

MAX_LENGTH = 4096
BOUNDARY = "qwen-nonthinking-generation-prefix + untruncated-completion + eos/v1"


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class PairTooLong(ValueError):
    """A preference pair exceeds the model input length."""


def _messages(raw: list[dict]) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("missing preference history")
    messages = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid preference message")
        role, content = item.get("role"), item.get("content")
        if (role not in {"system", "user", "assistant"} or not isinstance(content, str)
                or not content.strip() or any(item.get("tool_calls") or ())
                or item.get("function_call")):
            raise ValueError("unsupported or empty preference message")
        messages.append((role, content))
    return tuple(messages)


@dataclass(frozen=True)
class Pair:
    prompt_id: str
    messages: tuple[tuple[str, str], ...]
    chosen: str
    rejected: str
    source: str
    preference_type: str

    @classmethod
    def from_source(cls, raw: dict) -> Pair:
        chosen, rejected = _messages(raw.get("chosen")), _messages(raw.get("rejected"))
        if chosen[:-1] != rejected[:-1] or len(chosen) < 2:
            raise ValueError("preference histories have different context")
        if chosen[-1][0] != "assistant" or rejected[-1][0] != "assistant":
            raise ValueError("both preference completions must be assistant text")
        prompt_id = raw.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ValueError("source prompt_id is required")
        choice, refusal = chosen[-1][1], rejected[-1][1]
        if choice.strip() == refusal.strip():
            raise ValueError("equal preference completions")
        prompt = chosen[:-1]
        turns = [role for role, _ in prompt]
        if turns[0] == "system":
            turns = turns[1:]
        expected = (["user", "assistant"] * (len(turns) // 2)) + ["user"]
        if turns != expected:
            raise ValueError("prompt must end in user and alternate roles")
        source = re.split(r"-request-", prompt_id, maxsplit=1)[0]
        if source == prompt_id:
            source = str(raw.get("source") or "unspecified")
        return cls(prompt_id, prompt, choice, refusal, source,
                   str(raw.get("preference_type") or "unspecified"))

    def raw(self) -> dict:
        prompt = [{"role": role, "content": text} for role, text in self.messages]
        return {
            "prompt_id": self.prompt_id,
            "chosen": [*prompt, {"role": "assistant", "content": self.chosen}],
            "rejected": [*prompt, {"role": "assistant", "content": self.rejected}],
            "source": self.source,
            "preference_type": self.preference_type,
        }


@dataclass(frozen=True)
class EncodedPair:
    pair_sha256: str
    prompt: tuple[int, ...]
    chosen: tuple[int, ...]
    rejected: tuple[int, ...]

    def __post_init__(self):
        if not self.prompt or not self.chosen or not self.rejected or self.chosen == self.rejected:
            raise ValueError("encoded preference pair has no distinguishable completion")
        if any(type(token) is not int or token < 0 for side in
               (self.prompt, self.chosen, self.rejected) for token in side):
            raise ValueError("encoded preference pair contains an invalid token")

    @property
    def longest(self) -> int:
        return len(self.prompt) + max(len(self.chosen), len(self.rejected))


def render_pair(pair: Pair, tokenizer, *, max_length: int = MAX_LENGTH) -> EncodedPair:
    prompt = tokenizer.apply_chat_template(
        [{"role": role, "content": text} for role, text in pair.messages],
        tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False,
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("preference completion requires an EOS token")
    completions = [
        tuple(tokenizer.encode(text, add_special_tokens=False)) + (tokenizer.eos_token_id,)
        for text in (pair.chosen, pair.rejected)
    ]
    encoded = EncodedPair(digest(pair.raw()), tuple(prompt), *completions)
    if encoded.longest > max_length:
        raise PairTooLong("complete pair exceeds max_length")
    return encoded


@dataclass(frozen=True)
class ReferenceBinding:
    weights_sha256: str
    tokenizer_sha256: str
    template_sha256: str
    max_length: int = MAX_LENGTH
    boundary: str = BOUNDARY

    def __post_init__(self):
        for value in (self.weights_sha256, self.tokenizer_sha256, self.template_sha256):
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError("reference cache requires frozen weights, tokenizer and template")
        if self.boundary != BOUNDARY or type(self.max_length) is not int or self.max_length < 2:
            raise ValueError("invalid reference boundary")

    def key(self, pair: EncodedPair) -> str:
        if pair.longest > self.max_length:
            raise ValueError("pair does not fit the bound reference policy")
        return digest({
            "reference": vars(self), "pair": pair.pair_sha256, "prompt": pair.prompt,
            "chosen": pair.chosen, "rejected": pair.rejected,
        })
