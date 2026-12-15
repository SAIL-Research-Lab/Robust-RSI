"""Transport only the final assistant text out of a rollout."""

def assistant_text(completion):
    if not completion:
        return ""
    last = completion[-1]
    role = last.get("role") if isinstance(last, dict) else getattr(last, "role", "")
    if role != "assistant":
        return ""
    text = last.get("content") if isinstance(last, dict) else getattr(last, "content", "")
    return text or ""


def final_text(completion):
    return assistant_text(completion).split("</think>")[-1].strip()
