"""Bound rollout scheduler for Surogate f1e9a4bda877a912072cc31491d3b7d998fcc4e2."""

import asyncio
from collections import defaultdict
from hashlib import sha256

from surogate.grpo.orchestrator.scheduler import InflightRolloutInfo, Scheduler, get_task, run_rollout

from .rollout_training import bind_rollout


def seed_for(training_seed, group, ordinal):
    digest = sha256(f"{training_seed}:{group}:{ordinal}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1) + 1


class SeededScheduler(Scheduler):
    def __init__(self, *, runtime, **kwargs):
        super().__init__(**kwargs)
        self.runtime = runtime
        self.ordinals = defaultdict(int)

    async def generate_batch(self, step):
        budget = self.runtime.budget
        if budget is not None:
            budget.begin_batch(step, self.batch_size, self.rollouts_per_example,
                               self.max_inflight_rollouts, self.prefetch_batches)
        rollouts = await super().generate_batch(step)
        if budget is not None:
            budget.admit_batch(step, rollouts)
        return rollouts

    async def schedule_rollout(self, group_id):
        if self.rate_limiter:
            await self.rate_limiter.acquire()
        group = self.groups.get(group_id)
        if group is None or group.rollouts_to_schedule <= 0:
            return
        group.rollouts_to_schedule -= 1
        client_config = group.pinned_client
        if client_config is None:
            client_config = await self._select_least_loaded_client()
            if group_id not in self.groups:
                return
            group.pinned_client = client_config
        ordinal = self.ordinals[group_id]
        self.ordinals[group_id] += 1
        step = self.step
        sample_id = f"{group_id}:{ordinal}"
        example_id = group.example["example_id"]
        budget = self.runtime.budget
        if budget is not None:
            budget.dispatch(step, sample_id, group_id, example_id, self.inflight_rollout_count)
        seed = seed_for(self.runtime.training_seed, group_id, ordinal)
        sampling = dict(self.sampling_args, seed=seed)
        self.runtime.event("sampler-seeds", {"step": step, "sample_id": sample_id,
                                             "group": group_id, "example_id": example_id, "ordinal": ordinal, "seed": seed,
                                             "training_seed": self.runtime.training_seed,
                                             "temperature": sampling.get("temperature"), "top_p": sampling.get("top_p")})
        kwargs = dict(env=self.env, client=client_config, example=self._example_with_depth_cap(group.example),
                      model_name=self.model_name, sampling_args=sampling,
                      max_retries=0)

        async def sample():
            rollout = await run_rollout(**kwargs)
            if budget is not None:
                budget.record_return(step, sample_id)
            return bind_rollout(rollout, group=group_id, ordinal=ordinal, example_id=example_id,
                                runtime=self.runtime, step=step)

        task = asyncio.create_task(sample())
        self.inflight_requests[task] = InflightRolloutInfo(
            off_policy_steps=0, client_config=client_config, task=get_task(group.example), group_id=group_id,
        )
