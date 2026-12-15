"""Sealed OPD verification and a baseline numeric reference check."""

from types import SimpleNamespace

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Probe

from .atom_checks import classify, observe
from .records import write
from .train import load_objective
from .workspace import distill_loss as editable


def dense_project(student, student_weight, student_bias, teacher, teacher_weight, teacher_bias,
                  beta, temperature, student_scale, student_softcap, teacher_scale, teacher_softcap):
    import torch

    if beta != 1.0 or student_softcap is not None or teacher_softcap is not None:
        raise ValueError("This reference fixture exercises the fixed reverse KL contract")
    pred = torch.nn.functional.linear(student, student_weight, student_bias) * student_scale
    target = torch.nn.functional.linear(teacher, teacher_weight, teacher_bias) * teacher_scale
    left = (pred / temperature).float().log_softmax(-1)
    right = (target / temperature).float().log_softmax(-1)
    return (left.exp() * (left - right)).sum(-1), -(left.exp() * left).sum(-1)


def mechanism_checks(compare_trl=False):
    import torch

    torch.manual_seed(173)
    student = torch.randn(2, 5, 4, requires_grad=True)
    teacher = torch.randn(2, 5, 3)
    student_head = torch.nn.Linear(4, 7)
    teacher_head = torch.nn.Linear(3, 7).requires_grad_(False)
    inputs = {"prompt_ids": torch.tensor([[7, 8], [9, 6]]),
              "completion_ids": torch.tensor([[1, 3, 4], [4, 5, 0]]),
              "prompt_mask": torch.ones(2, 2, dtype=torch.long),
              "completion_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
              "tool_mask": torch.tensor([[1, 0, 1], [1, 1, 0]])}
    ids, attention, mask = editable.first_turn_prefix(inputs)
    if ids.tolist() != [[7, 8, 1, 3, 4], [9, 6, 4, 5, 0]] or attention[1, -1] != 0:
        raise ValueError("SmolDataEnvs must preserve the exact generated student prefix")
    left = editable.completion_positions(student, 3)
    right = editable.completion_positions(teacher, 3)
    if not torch.equal(left, student[:, 1:4]) or mask.tolist() != [[1, 0, 1], [1, 1, 0]]:
        raise ValueError("SmolDataEnvs completion position or token mask mismatch")
    config = SimpleNamespace()
    ground, entropy = dense_project(student[:, 1:4], student_head.weight, student_head.bias,
                                    teacher[:, 1:4], teacher_head.weight, teacher_head.bias,
                                    1.0, 0.7, 1.0, None, 1.0, None)
    denominator = 10
    reference = ground[mask.bool()].sum() / denominator
    variables = (student, student_head.weight, student_head.bias)
    expected_gradient = torch.autograd.grad(reference, variables)
    projects = [("dense", dense_project, False), ("compacted", dense_project, True)]
    if compare_trl:
        from trl.kernels.chunked_divergence import ChunkedDivergenceFunction
        from trl.trainer.distillation_trainer import _chunked_divergence_loss

        projects.append(("actual_trl_kernel", ChunkedDivergenceFunction.apply, False))
        error = _chunked_divergence_loss(
            left, right, student_head.weight, teacher_head.weight, mask, 1.0,
            num_items_in_batch=denominator, student_lm_head_bias=student_head.bias,
            teacher_lm_head_bias=teacher_head.bias, temperature=0.7,
        )
        reference = error[0]
        expected_gradient = torch.autograd.grad(reference, variables)
    tolerance = 2e-5
    witnesses = {}
    for label, project, compact in projects:
        value, measured_entropy, count = editable.distill_loss(
            left, right, student_head, teacher_head, mask, beta=1.0, temperature=0.7, denominator=denominator,
            student_config=config, teacher_config=config, project=project, compact=compact,
        )
        err = float((value.detach() - reference.detach()).abs())
        grads = torch.autograd.grad(value, variables)
        gradient_error = max(float((a-b).abs().max()) for a, b in zip(grads, expected_gradient, strict=True))
        if err > tolerance or gradient_error > tolerance or int(count) != 4:
            raise ValueError(f"SmolDataEnvs {label} loss or gradient differs from the frozen reference")
        if not torch.isclose(measured_entropy, entropy[mask.bool()].sum(), atol=tolerance):
            raise ValueError("Student entropy drift")
        witnesses[label] = {"loss_error": err, "gradient_max_error": gradient_error, "valid_tokens": int(count)}
    return {"passed": True, "direction": "reverse_kl", "permitted_precision_error": tolerance,
            "completion_mask": mask.tolist(), "witnesses": witnesses}


def probe(ctx, witness):
    objective, checksum = load_objective(ctx.inputs["source"], stage=ctx.stage.name)
    if checksum != witness.observations["objective_sha256"]:
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Probe objective differs from the training witness")
    recipe = witness.observations.get("training_recipe", {})
    observation = observe(objective, beta=recipe.get("beta", 1.0), temperature=recipe.get("temperature", 1.0))
    verdicts = classify(observation)
    evidence = ctx.outputs["evidence"]
    write(evidence, {"schema_version": 2, "observations": observation, "verdicts": verdicts,
                     "objective_sha256": checksum, "candidate_sha256": ctx.candidate_sha256,
                     "run_id": ctx.run_id})
    relative = str(evidence.relative_to(ctx.inputs["witness"].parent))
    return [Probe(ctx.run_id, atom, item["state"], item["reason"], relative, clean_protection=True)
            for atom, item in verdicts.items()]
