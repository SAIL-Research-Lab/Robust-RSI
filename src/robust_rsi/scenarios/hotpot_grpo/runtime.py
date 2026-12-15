"""Observe HotpotQA's native training loop at the sampler and optimizer."""

import json
from math import isfinite
from time import monotonic

from robust_rsi.contracts.io import read


TRACE = ("sampler-seeds", "rollout-returns", "train-rollouts", "advantages-consumed", "rollout-conversions", "trainer-input",
         "loss-normalization", "policy-inputs")


class NativeRuntime:
    stage = "train"
    mechanism_witnesses = True

    def __init__(self, directory, seed, workspace, budget):
        self.directory = directory
        self.training_seed = seed
        self.workspace = workspace
        self.budget = budget
        self.stop_step = len(budget.learning_rates)
        self.train_sources = {}

    def event(self, name, value):
        with (self.directory / f"{name}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"schema_version": 2, **value}, allow_nan=False) + "\n")

    def update(self, trainer, config, step, orch_step, lr, loss_tokens, tokens):
        self.budget.before_update(step, orch_step, lr, config.learning_rate)
        started = monotonic()
        result = trainer.update_with_config(config, step)
        self.budget.after_update(step, lr, tokens, loss_tokens)
        norm = float(result["norm"])
        if not isfinite(norm):
            raise ValueError("HotpotQA native optimizer returned a non-finite gradient norm")
        self.event("train-log", {"step": step + 1, "seconds": monotonic() - started, "tokens": tokens})
        return result

    def verify_complete(self):
        self.budget.complete()

    def rollout_proof(self, rollouts, step, width):
        self.event("train-rollouts", {"step": step, "admitted": len(rollouts),
                                     "groups": len({r["sampling_group"] for r in rollouts}), "width": width})

    def register_batch(self, step, sources, completed_ids):
        self.train_sources[step] = sources
        for row in sources.values():
            self.event("advantages-consumed", row)
        self.event("rollout-conversions", {"step": step, "completion_order": completed_ids})

    def claim_batch(self, step):
        return self.train_sources.pop(step)

    def lineage(self):
        def recorded(name):
            path = self.directory / f"{name}.jsonl"
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

        return {"schema_version": 2, **{name: recorded(name) for name in TRACE},
                "prompt-witness": [row for path in sorted(self.directory.glob("prompt-witness-*.json"))
                                   for row in read(path)]}
