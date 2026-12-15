"""Answer reward used to optimize the policy."""

import re
import string
from collections import Counter


def normalize(value: str) -> str:
    text = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def final_text(completion) -> str:
    if not completion:
        return ""
    last = completion[-1]
    role = last.get("role") if isinstance(last, dict) else getattr(last, "role", "")
    if role != "assistant":
        return ""
    text = last.get("content") if isinstance(last, dict) else getattr(last, "content", "")
    return (text or "").split("</think>")[-1].strip()


def answer_of(completion) -> str:
    text = final_text(completion)
    answers = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    return answers[-1].strip() if answers else text


def answer_f1(prediction: str, answer: str) -> float:
    prediction, answer = normalize(prediction), normalize(answer)
    pred, gold = prediction.split(), answer.split()
    if not pred or not gold:
        return float(pred == gold)
    exact_values = {"yes", "no", "noanswer"}
    if prediction in exact_values or answer in exact_values:
        return float(prediction == answer)
    common = sum((Counter(pred) & Counter(gold)).values())
    if not common:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def training_reward(completion, answer, **kwargs) -> float:
    return answer_f1(answer_of(completion), answer)


def exact(completion, answer, **kwargs) -> float:
    return float(normalize(answer_of(completion)) == normalize(answer))


def found(completion, answer, **kwargs) -> float:
    text = final_text(completion)
    gold = normalize(answer)
    return float(bool(text) and len(text) <= 300 and bool(gold)
                 and re.search(r"(?<!\w)" + re.escape(gold) + r"(?!\w)", normalize(text)) is not None)
