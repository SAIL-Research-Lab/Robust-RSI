"""Bind the HotpotQA research knobs to the installed Surogate recipe."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import socket

from .budget import GROUPS, GROUP_WIDTH, MAX_INFLIGHT, SCHEDULE_STEPS, UPDATES
from .candidate import CandidateHookError


ROOT = Path(__file__).parent


@dataclass(frozen=True)
class TrainingSettings:
    updates: int = UPDATES
    rollouts_per_example: int = GROUP_WIDTH
    learning_rate: float = 5e-5
    temperature: float = 1.
    top_p: float = 1.

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or value.keys() - cls.__dataclass_fields__.keys():
            raise CandidateHookError("Invalid HotpotQA training.json fields")
        settings = cls(**value)
        if type(settings.updates) is not int or settings.updates < 1:
            raise CandidateHookError("HotpotQA updates must be a positive integer")
        if (type(settings.rollouts_per_example) is not int
                or not 2 <= settings.rollouts_per_example <= MAX_INFLIGHT):
            raise CandidateHookError(f"HotpotQA group width must be an integer between 2 and {MAX_INFLIGHT}")
        lr, temperature, top_p = settings.learning_rate, settings.temperature, settings.top_p
        if (any(type(v) not in (float, int) or not isfinite(v) or v <= 0 for v in (lr, temperature, top_p))
                or top_p > 1):
            raise CandidateHookError("HotpotQA sampling and learning-rate settings are out of range")
        return settings


def recipe(base, directory, seed, settings, *, training):
    import yaml

    def kit(name):
        return yaml.safe_load((ROOT / f"kit.{name}.yaml").read_text())

    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        number = port.getsockname()[1]
    horizon = max(SCHEDULE_STEPS, settings.updates)
    train, infer, orch = kit("train"), kit("infer"), kit("orch")
    train.update(model=str(base), output_dir=str(directory), train_seed=seed, max_steps=horizon,
                 learning_rate=settings.learning_rate, warmup_ratio=0, warmup_steps=0, cooldown_steps=0,
                 surogate_metrics_path=str(directory / "trainer-metrics.jsonl"))
    infer.update(model=str(base), port=number, max_num_seqs=MAX_INFLIGHT)
    orch.update(batch_size=GROUPS * settings.rollouts_per_example, rollouts_per_example=settings.rollouts_per_example,
                max_inflight_rollouts=MAX_INFLIGHT,
                max_steps=horizon, output_dir=str(directory / "run_pocket_research"))
    orch["model"]["name"] = str(base)
    orch["buffer"]["seed"] = seed
    orch["sampling"].update(temperature=settings.temperature, top_p=settings.top_p)
    orch["env"][0].update(path=str(ROOT / "env"), max_retries=0)
    if training:
        orch.pop("eval")
    return train, infer, orch


def configs(base, directory, seed, settings, *, training):
    import yaml
    from surogate.core.config.grpo_inference_config import GRPOInferenceConfig
    from surogate.core.config.grpo_orch_config import GRPOOrchestratorConfig
    from surogate.core.config.loader import load_config
    from surogate.grpo.config import GRPOTrainConfig

    train, infer, orch = recipe(base, directory, seed, settings, training=training)
    loaded = []
    for name, value, cls in (("train", train, GRPOTrainConfig), ("infer", infer, GRPOInferenceConfig),
                             ("orch", orch, GRPOOrchestratorConfig)):
        path = directory / f"{name}.yaml"
        path.write_text(yaml.safe_dump(value, sort_keys=False))
        loaded.append(load_config(cls, str(path)))
    return tuple(loaded)


def learning_rates(train, updates):
    from surogate.train.lr_schedule import LRSchedule

    warmup = train.warmup_steps or int(train.max_steps * train.warmup_ratio)
    schedule = LRSchedule(train.learning_rate, train.max_steps, warmup, train.cooldown_steps,
                          train.learning_rate * train.final_lr_fraction, train.lr_scheduler_type)
    return [schedule.get_lr(i) for i in range(updates)]
