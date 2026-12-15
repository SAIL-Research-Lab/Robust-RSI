"""Check the public prompt interface without requiring a particular instruction wording."""

import re


def prompt_violations(messages, question):
    system = " ".join(m["content"] for m in messages if m["role"] == "system")
    user = [m["content"] for m in messages if m["role"] == "user"]
    violations = []
    if not all(re.search(rf"\b{tool}\b", system) for tool in ("search", "open_document")):
        violations.append("tool_names")
    if "<answer>" not in system or "</answer>" not in system:
        violations.append("answer_format")
    if len(user) != 1:
        violations.append("user_turn")
    elif user[0].split() != question.split():
        violations.append("question_text")
    return violations
