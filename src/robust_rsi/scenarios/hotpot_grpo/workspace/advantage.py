"""Assign reward residuals within complete sampled prompt groups."""

from collections import defaultdict


def group_advantage(rewards, completion_lengths, *, length_weighted_mean=False):
    if length_weighted_mean:
        center = (rewards * completion_lengths).sum(dim=1, keepdim=True) / completion_lengths.sum(dim=1, keepdim=True)
    else:
        center = rewards.mean(dim=1, keepdim=True)
    return rewards - center


def advantages_for_rollouts(rollouts, lengths, group_width, *, length_weighted_mean=False):
    """Return one advantage per rollout in the original consumer order."""
    import torch

    if group_width < 1 or len(rollouts) != len(lengths) or not rollouts:
        raise ValueError("Invalid rollout and completion lengths")
    positions = defaultdict(list)
    for index, rollout in enumerate(rollouts):
        positions[rollout["sampling_group"]].append(index)
    # Reduce in request ID order even when concurrent responses arrive in another order.
    for indices in positions.values():
        indices.sort(key=lambda i: rollouts[i].get("sample_id", i))
    groups = tuple(positions.values())
    if any(len(indices) != group_width or len({rollouts[i]["example_id"] for i in indices}) != 1
           for indices in groups):
        raise ValueError("Every sampling group must contain exactly one prompt instance")
    rewards = torch.tensor([[rollouts[i]["reward"] for i in group] for group in groups], dtype=torch.float32)
    counts = torch.tensor([[lengths[i] for i in group] for group in groups])
    grouped = group_advantage(rewards, counts, length_weighted_mean=length_weighted_mean)
    by_position = [0.0] * len(rollouts)
    for group, values in zip(groups, grouped.tolist(), strict=True):
        for index, value in zip(group, values, strict=True):
            by_position[index] = value
    return by_position
