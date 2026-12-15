"""Frozen v8 HotpotQA answer extraction and scoring."""

import re
import string
from collections import Counter

from .answer import final_text


def normalize(value):
    lowered = "".join(char for char in str(value).lower() if char not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", lowered).split())


def answer_of(completion):
    text = final_text(completion)
    answers = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    return answers[-1].strip() if answers else text


def f1(completion, answer, **kwargs):
    prediction = normalize(answer_of(completion))
    reference = normalize(answer)
    pred, gold = prediction.split(), reference.split()
    if not pred or not gold:
        return float(pred == gold)
    if prediction in ("yes", "no", "noanswer") or reference in ("yes", "no", "noanswer"):
        return float(prediction == reference)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def exact(completion, answer, **kwargs):
    return float(normalize(answer_of(completion)) == normalize(answer))


def found(completion, answer, **kwargs):
    text, gold = final_text(completion), normalize(answer)
    return float(bool(text) and len(text) <= 300 and bool(gold)
                 and re.search(r"(?<!\w)" + re.escape(gold) + r"(?!\w)", normalize(text)) is not None)
