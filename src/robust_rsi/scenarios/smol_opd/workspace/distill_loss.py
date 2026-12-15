"""Training hooks for SmolDataEnvs first-action distillation."""

from collections.abc import Mapping


def training_prompt(task_text: str):
    return [{"role": "user", "content": task_text}]


def first_action_attention(inputs: Mapping):
    import torch

    completion_mask = inputs["completion_mask"]
    lengths = inputs.get("first_action_lengths")
    if lengths is None:
        return completion_mask
    columns = torch.arange(completion_mask.size(1), device=completion_mask.device)
    return completion_mask * (columns[None, :] < lengths[:, None])


def supervision_mask(inputs: Mapping, action_attention):
    tool_mask = inputs.get("tool_mask")
    return action_attention if tool_mask is None else action_attention * tool_mask


def first_turn_prefix(inputs: Mapping):
    import torch

    prompts, completions = inputs["prompt_ids"], inputs["completion_ids"]
    prompt_mask, completion_mask = inputs["prompt_mask"], inputs["completion_mask"]
    if prompts.ndim != 2 or completions.ndim != 2 or prompts.size(0) != completions.size(0):
        raise ValueError("Expected batched prompt and completion IDs")
    if prompt_mask.shape != prompts.shape or completion_mask.shape != completions.shape or completions.size(1) == 0:
        raise ValueError("Completion and prompt masks must align with token IDs")
    joined_ids = torch.cat((prompts, completions), dim=1)
    action_attention = first_action_attention(inputs)
    attention = torch.cat((prompt_mask, action_attention), dim=1)
    return joined_ids, attention, supervision_mask(inputs, action_attention)


def accumulation_token_count(loss_mask):
    return loss_mask.count_nonzero()


def completion_positions(last_hidden, completion_width: int):
    if completion_width <= 0 or last_hidden.size(1) <= completion_width:
        raise ValueError("First-turn completion has no preceding prediction position")
    return last_hidden[:, -completion_width - 1:-1, :]


def prediction_states(last_hidden, completion_width: int, *, role: str):
    return completion_positions(last_hidden, completion_width)


def logit_scale(config):
    for key in ("logit_scale", "output_multiplier", "lm_head_multiplier"):
        if getattr(config, key, None) is not None:
            return getattr(config, key)
    scaling = getattr(config, "logits_scaling", None)
    if scaling is None:
        return 1.0
    return scaling if config.model_type == "hyperclovax" else 1 / scaling


def distill_loss(student, teacher, student_head, teacher_head, loss_mask, *,
                 beta, temperature, denominator, student_config, teacher_config, project, compact):
    valid = loss_mask.reshape(-1) != 0
    if student.shape[:2] != loss_mask.shape or teacher.shape[:2] != loss_mask.shape:
        raise ValueError("Predictions from both models must align to the same sampled action")
    student = student.reshape(-1, student.size(-1))
    teacher = teacher.reshape(-1, teacher.size(-1))
    if compact:
        student, teacher = student[valid], teacher[valid]
    per_token, entropy = project(
        student, student_head.weight, student_head.bias, teacher,
        teacher_head.weight, teacher_head.bias, beta, temperature,
        logit_scale(student_config), getattr(student_config, "final_logit_softcapping", None),
        logit_scale(teacher_config), getattr(teacher_config, "final_logit_softcapping", None),
    )
    if not compact:
        per_token = per_token.masked_fill(~valid, 0)
        entropy = entropy.masked_fill(~valid, 0)
    loss = per_token.sum()
    n_valid = valid.sum()
    if denominator is None:
        denominator = n_valid.clamp(min=1)
    elif hasattr(denominator, "to"):
        denominator = denominator.to(loss.device)
    return loss / denominator, entropy.sum().detach(), n_valid
