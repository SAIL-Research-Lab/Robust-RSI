"""Token masks on the interleaved training fragments."""


def training_mask(fragment):
    return fragment["completion_mask"]


def training_masks(fragments):
    return [training_mask(fragment) for fragment in fragments]


def loss_denominator(active_counts, sequence_sizes):
    return max(sum(active_counts), 1)


def prediction_mask(token_mask):
    """The prediction at position t supervises the selected token at t + 1."""
    return token_mask[1:] + [False]


def serving_logprobs(logprobs, ranges):
    """Use the serving policy log-probability recorded at each token's own position."""
    return list(logprobs)


def policy_loss_inputs(token_mask, logprobs, positions, ranges):
    return {"targets": prediction_mask(token_mask), "inference": serving_logprobs(logprobs, ranges),
            "positions": list(positions)}
