"""Select training trajectories and route their computed advantages."""


def is_trainable(rollout):
    return rollout["has_trajectory"] and not rollout["has_error"]


def trainable_rollouts(rollouts):
    return [is_trainable(rollout) for rollout in rollouts]


def attach_advantages(completed_ids, by_sample_id):
    """Return the score assigned to each asynchronously prepared trajectory."""
    return {sample_id: by_sample_id[sample_id] for sample_id in completed_ids}
