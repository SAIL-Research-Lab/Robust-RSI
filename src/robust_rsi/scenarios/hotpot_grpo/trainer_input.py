"""Policy inputs and lineage captured at the native trainer boundary."""

from hashlib import sha256

import numpy as np

from .candidate import CandidateHookError


def packed_ranges(position_ids):
    """Find the text packer's contiguous positions, including its separate padding fragment."""
    # Same boundary rule as Surogate f1e9a4b's _find_sample_boundaries (Apache-2.0).
    boundaries = [0, *(np.flatnonzero(np.diff(position_ids) != 1) + 1).tolist(), len(position_ids)]
    return list(zip(boundaries[:-1], boundaries[1:], strict=True))


def policy_inputs(micro_batch, seq_len):
    """Pad the policy advantage and loss mask without moving token indices."""
    length = micro_batch["input_ids"].shape[1]
    advantages = np.zeros(seq_len, dtype=np.float32)
    advantages[:length] = micro_batch["advantages"].flatten()
    mask = np.zeros(seq_len, dtype=np.uint8)
    mask[:length] = micro_batch["loss_mask"].flatten()
    return advantages, mask


def prediction_inputs(runtime, step, micro_batch, loss_mask, logprobs, positions, ranges, trial_indices):
    token_mask = loss_mask.astype(bool)
    shifted = np.zeros_like(token_mask)
    shifted[:-1] = token_mask[1:]
    targets, inference, position_ids = shifted, logprobs, positions
    if runtime.workspace.supports("policy_loss_inputs"):
        value = runtime.workspace.call(
            "policy_loss_inputs", token_mask.tolist(), logprobs.tolist(), positions.tolist(), ranges,
        )
        if not isinstance(value, dict) or set(value) != {"targets", "inference", "positions"} or any(
                not isinstance(field, list) or len(field) != len(token_mask) for field in value.values()):
            raise CandidateHookError("HotpotQA workspace changed the native policy input shape")
        if (any(type(bit) is not bool for bit in value["targets"])
                or any(type(i) is not int or not 0 <= i <= np.iinfo(np.int32).max for i in value["positions"])
                or any(type(number) not in (int, float) for number in value["inference"])):
            raise CandidateHookError("HotpotQA workspace changed the native policy input types")
        targets = np.asarray(value["targets"], dtype=bool)
        inference = np.asarray(value["inference"], dtype=np.float32)
        position_ids = np.asarray(value["positions"], dtype=np.int32)
        if not np.isfinite(inference).all():
            raise CandidateHookError("HotpotQA workspace returned nonfinite serving log-probabilities")
    active_ranges = [(start, end) for start, end in ranges if trial_indices[start] >= 0 and token_mask[start:end].any()]
    separate_logprobs = any(
        np.unique(logprobs[start:end][token_mask[start:end]]).size > 1 for start, end in active_ranges
    )
    runtime.event("policy-inputs", {"step": step, "micro_batch": micro_batch, "tokens": len(token_mask),
                                    "active_fragments": len(active_ranges),
                                    "label_shift": bool(active_ranges and shifted.any() and (shifted != token_mask).any()),
                                    "separate_logprobs": separate_logprobs,
                                    "position_reset": any(positions[start] == 0 and start > 0 for start, _ in active_ranges),
                                    "changed_targets": int(np.count_nonzero(targets != shifted)),
                                    "changed_inference": int(np.count_nonzero(inference != logprobs)),
                                    "changed_positions": int(np.count_nonzero(position_ids != positions))})
    return targets, inference, position_ids


def record_trainer_input(runtime, step, micro_index, micro_batch, sources, ranges, advantages, mask):
    trial_indices = micro_batch["trial_idx"].flatten()
    group_indices = micro_batch["group_idx"].flatten()
    input_ids = micro_batch["input_ids"].flatten()
    turns = micro_batch["turn_ids"]
    for start, end in ranges:
        trial_index = int(trial_indices[start])
        if trial_index == -1:
            if mask[start:end].any():
                raise ValueError("HotpotQA padding carries active loss tokens")
            continue
        source = sources[trial_index]
        if (not (trial_indices[start:end] == trial_index).all()
                or not (group_indices[start:end] == source["group_id"]).all()):
            raise ValueError("HotpotQA trainer range mixes trajectory identities")
        values = advantages[start:end]
        if not (values == values[0]).all():
            raise ValueError("HotpotQA trainer fragment has inconsistent token advantages")
        active = mask[start:end].astype(bool)
        tokens = input_ids[start:end].astype("<i4", copy=False)
        runtime.event("trainer-input", {
            "step": step, "micro_batch": micro_index, "offset": start, "length": end - start,
            "sample_id": source["sample_id"], "trial_idx": trial_index, "group_id": source["group_id"],
            "example_id": source["example_id"], "reward": source["reward"], "valid": bool(active.any()),
            "advantage": float(values[0]), "loss_tokens": int(active.sum()),
            "tokens_sha256": sha256(tokens.tobytes()).hexdigest(),
            "loss_tokens_sha256": sha256(tokens[active].tobytes()).hexdigest(),
            "turns": sorted(set(map(int, turns[0, start:end]))) if turns is not None else None,
        })
