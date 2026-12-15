"""Map the optimizer cursor to the learning rate for the declared data budget."""

import math


def total_updates(rows, settings):
    updates_per_epoch = math.ceil(rows / settings["batch_size"])
    return settings["epochs"] * updates_per_epoch


def multiplier(update, total):
    warmup = min(3, total)
    if update < warmup:
        return (update + 1) / warmup
    fraction = min(1, (update - warmup) / max(1, total - warmup - 1))
    return 0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2
