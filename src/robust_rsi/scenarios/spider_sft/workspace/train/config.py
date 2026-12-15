"""Load training settings and apply configuration overrides."""

from copy import deepcopy
from pathlib import Path
import tomllib


SECTIONS = {
    "training": {"seed", "learning_rate", "weight_decay", "batch_size", "microbatch_size",
                 "epochs", "max_steps", "max_length", "padding_multiple", "pad_policy", "clip_norm"},
    "adapter": {"rank", "alpha", "dropout", "target_pattern"},
    "evaluation": {"batch_size", "padding", "context_tokens", "new_tokens"},
}


def overlay(target, source):
    for group, fields in source.items():
        if group not in SECTIONS or not isinstance(fields, dict):
            raise ValueError(f"Unknown settings group {group}")
        unknown = fields.keys() - SECTIONS[group]
        if unknown:
            raise ValueError(f"Unknown {group} settings {sorted(unknown)}")
        target[group].update(fields)
    return target


def load_config(path, profile=None, overrides=None):
    with Path(path).open("rb") as stream:
        document = tomllib.load(stream)
    profiles = document.pop("profiles", {})
    merged = overlay({group: {} for group in SECTIONS}, document)
    if profile is not None:
        if profile in profiles:
            overlay(merged, profiles[profile])
        elif profile not in {"development", "final"}:
            raise ValueError(f"Unknown run profile {profile}")
    overlay(merged, overrides or {})
    validate(merged)
    return deepcopy(merged)


def positive_integer(settings, name):
    value = settings[name]
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate(config):
    training, adapter, evaluation = (config[name] for name in SECTIONS)
    for key in ("batch_size", "microbatch_size", "epochs", "max_length", "padding_multiple"):
        positive_integer(training, key)
    if "max_steps" in training:
        positive_integer(training, "max_steps")
    for key in ("rank", "alpha"):
        positive_integer(adapter, key)
    for key in ("batch_size", "context_tokens", "new_tokens"):
        positive_integer(evaluation, key)
    if training["microbatch_size"] > training["batch_size"]:
        raise ValueError("Microbatch size exceeds the effective batch size")
    if not 0 < training["learning_rate"] < 1 or training["weight_decay"] < 0 or training["clip_norm"] < 0:
        raise ValueError("Invalid optimizer settings")
    if not 0 <= adapter["dropout"] < 1:
        raise ValueError("Invalid adapter dropout")
    if training["pad_policy"] not in {"tokenizer", "end_of_turn"}:
        raise ValueError("Unsupported training padding convention")
    if "padding" in evaluation and evaluation["padding"] not in {"left", "right"}:
        raise ValueError("Unsupported evaluation padding convention")


def training_pad(tokenizer, settings):
    if settings["pad_policy"] == "end_of_turn":
        pad_id = tokenizer.eos_token_id
    else:
        pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Selected tokenizer has no training padding token")
    return pad_id
