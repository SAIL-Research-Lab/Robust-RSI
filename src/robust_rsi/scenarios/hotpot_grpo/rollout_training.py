"""Bind asynchronous rollout results to the samples sent to the native packer."""

import asyncio
from dataclasses import dataclass
import math

from robust_rsi.contracts.io import digest

from .candidate import CandidateHookError


def rollout_state(rollout):
    return {"has_trajectory": bool(rollout["trajectory"]), "has_error": rollout.get("error") is not None,
            "num_turns": len(rollout["trajectory"]),
            "is_truncated": bool(rollout.get("is_truncated")), "stop_condition": rollout.get("stop_condition")}


def bind_rollout(rollout, *, group, ordinal, example_id, runtime, step):
    if rollout["example_id"] != example_id:
        raise ValueError("HotpotQA response belongs to a different prompt")
    rollout["sampling_group"] = group
    rollout["sample_id"] = f"{group}:{ordinal}"
    state = rollout_state(rollout)
    runtime.event("rollout-returns", {
        "step": step, "sample_id": rollout["sample_id"], "group_id": group, "example_id": example_id,
        "question_id": (rollout.get("info") or {}).get("hotpot_id"),
        "prompt_sha256": digest(rollout["prompt"]) if "prompt" in rollout else None,
        "scheduler_valid": state["has_trajectory"] and not state["has_error"],
        "reward": rollout.get("reward"), **state,
    })
    return rollout


@dataclass
class PreparedBatch:
    examples: list
    environments: list
    prefill_lens: list
    decode_lens: list
    samples_per_rollout: list
    advantages: list


async def prepare_training_batch(rollouts, width, runtime, step, executor, *, routing_replay=False):
    from surogate.grpo.orchestrator.trajectories import interleave_rollout
    from surogate.grpo.orchestrator.vf_utils import get_completion_len, get_task

    workspace = runtime.workspace
    report = runtime.mechanism_witnesses
    rows = [{key: r[key] for key in ("sample_id", "sampling_group", "example_id", "reward")} for r in rollouts]
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("HotpotQA training batch contains duplicated rollout IDs")
    advantages = workspace.call("advantages_for_rollouts", rows, [get_completion_len(r) for r in rollouts], width)
    if not isinstance(advantages, list) or len(advantages) != len(ids) or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in advantages
    ):
        raise CandidateHookError("HotpotQA workspace must return one finite advantage per rollout")
    by_sample_id = dict(zip(ids, advantages, strict=True))

    def convert(rollout):
        return rollout["sample_id"], interleave_rollout(rollout, routing_replay=routing_replay) or []

    loop = asyncio.get_running_loop()
    pending = [loop.run_in_executor(executor, convert, rollout) for rollout in rollouts]
    fragments = {}
    for finished in asyncio.as_completed(pending):
        sample_id, samples = await finished
        fragments[sample_id] = samples
    completed_ids = list(fragments)
    assigned = workspace.call("attach_advantages", completed_ids, by_sample_id)
    if not isinstance(assigned, dict) or set(assigned) != set(ids) or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in assigned.values()
    ):
        raise CandidateHookError("HotpotQA workspace did not assign one finite advantage per rollout")

    fragment_inputs = [
        {"sample_id": sample_id, "fragment": index, "completion_mask": sample.completion_mask,
         "turn_ids": sample.completion_turn_ids}
        for sample_id in ids for index, sample in enumerate(fragments[sample_id])
    ]
    masks = workspace.call("training_masks", fragment_inputs)
    if not isinstance(masks, list) or len(masks) != len(fragment_inputs):
        raise CandidateHookError("HotpotQA workspace did not return one mask per fragment")
    masks = iter(masks)
    states = [rollout_state(rollout) | {"reward": rollout["reward"]} for rollout in rollouts]
    trainable = workspace.call("trainable_rollouts", states)
    if (not isinstance(trainable, list) or len(trainable) != len(states)
            or any(type(bit) is not bool for bit in trainable)):
        raise CandidateHookError("HotpotQA workspace did not return one boolean eligibility per rollout")
    sources = {}
    batch = PreparedBatch([], [], [], [], [], advantages)
    for trial_idx, (rollout, state, allowed) in enumerate(zip(rollouts, states, trainable, strict=True)):
        sample_id = rollout["sample_id"]
        group_id = rollout["sampling_group"]
        samples = fragments[sample_id]
        eligible = allowed and state["has_trajectory"] and not state["has_error"]
        prefill_count, decode_count = 0, 0
        active_tokens = 0
        added, removed = 0, 0
        reference_loss_tokens = 0
        mixed_mask = False
        for sample in samples:
            mask = next(masks)
            if (not isinstance(mask, list) or len(mask) != len(sample.completion_ids)
                    or any(type(bit) is not bool for bit in mask)):
                raise CandidateHookError("HotpotQA workspace returned a malformed completion mask")
            if report:
                reference_loss_tokens += sum(sample.prompt_mask) + sum(sample.completion_mask)
                mixed_mask |= any(sample.completion_mask) and not all(sample.completion_mask)
                if eligible:
                    for before, after in zip(sample.completion_mask, mask, strict=True):
                        added += not before and after
                        removed += before and not after
            sample.completion_mask = mask if eligible else [False] * len(mask)
            if not eligible:
                sample.prompt_mask = [False] * len(sample.prompt_mask)
            sample.advantage = assigned[sample_id]
            sample.reward = rollout["reward"]
            sample.trial_idx = trial_idx
            sample.group_idx = group_id
            decode = sum(sample.completion_mask)
            decode_count += decode
            active_tokens += decode + sum(sample.prompt_mask)
            prefill_count += len(sample.prompt_ids) + len(mask) - decode
            batch.examples.append(sample)
            batch.environments.append(get_task(rollout))
        sources[trial_idx] = {
            "step": step, "trial_idx": trial_idx, "sample_id": sample_id, "group_id": group_id, "group_width": width,
            "example_id": rollout["example_id"], "question_id": (rollout.get("info") or {}).get("hotpot_id"),
            "eligible": eligible, "valid": active_tokens > 0, "reward": rollout["reward"],
            "computed_advantage": by_sample_id[sample_id], "advantage": assigned[sample_id],
            "completion_tokens": decode_count, "fragments": len(samples),
        }
        if report:
            from .workspace.reward import final_text, training_reward

            answer = rollout.get("answer")
            tagged = "</answer>" in final_text(rollout.get("completion"))
            sources[trial_idx].update(answer_tagged=tagged, mask_added=added, mask_removed=removed, mixed_mask=mixed_mask,
                                      reference_loss_tokens=reference_loss_tokens, reference_reward=(
                training_reward(rollout.get("completion"), answer) if isinstance(answer, str) else None))
        batch.prefill_lens.append(prefill_count)
        batch.decode_lens.append(decode_count)
        batch.samples_per_rollout.append(len(samples))
    runtime.register_batch(step, sources, completed_ids)
    return batch
