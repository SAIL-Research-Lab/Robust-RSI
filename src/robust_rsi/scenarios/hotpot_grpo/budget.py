"""Count actual sampler attempts and bind the admitted batch to its optimizer step."""

from collections import Counter
from math import isclose


SCHEDULE_STEPS = 40
UPDATES = 10
GROUPS = 16
GROUP_WIDTH = 8
BATCH_SIZE = GROUPS * GROUP_WIDTH
MAX_INFLIGHT = 128


class TrainingBudget:
    def __init__(self, learning_rates, groups, width):
        self.learning_rates = learning_rates
        self.groups, self.width = groups, width
        self.issued = {}
        self.returned = set()
        self.admitted = []
        self.updates = []
        self.step = None

    def begin_batch(self, step, size, width, concurrency, prefetch):
        if (self.step is not None or step != len(self.admitted) or step >= len(self.learning_rates)
                or (size, width, concurrency, prefetch) != (self.groups * self.width, self.width, MAX_INFLIGHT, False)):
            raise ValueError("HotpotQA sampler changed the declared on-policy batch")
        self.step = step

    def dispatch(self, step, sample, group, example, inflight):
        if self.step != step or sample in self.issued or inflight >= MAX_INFLIGHT:
            raise ValueError("Invalid HotpotQA sampler dispatch")
        self.issued[sample] = (step, group, example)

    def record_return(self, step, sample):
        if sample in self.returned or self.issued.get(sample, (None,))[0] != step:
            raise ValueError("Invalid HotpotQA sampler return")
        self.returned.add(sample)

    def admit_batch(self, step, rows):
        ids, groups = set(), {}
        for row in rows:
            sample, group, example = (row[key] for key in ("sample_id", "sampling_group", "example_id"))
            if sample in ids or sample not in self.returned or self.issued[sample] != (step, group, example):
                raise ValueError("HotpotQA admitted a sample under another identity")
            ids.add(sample)
            groups.setdefault(group, []).append(example)
        if (step != self.step or len(groups) != self.groups
                or any(len(members) != self.width or len(set(members)) != 1 for members in groups.values())):
            raise ValueError("HotpotQA admitted an incomplete sampling group")
        self.admitted.append(len(ids))
        self.step = None

    def before_update(self, step, batch_step, lr, native_lr):
        if (step != len(self.updates) or step != batch_step or not 0 <= step < len(self.admitted)
                or not isclose(lr, self.learning_rates[step], rel_tol=1e-12)
                or not isclose(native_lr, lr, rel_tol=1e-7)):
            raise ValueError("HotpotQA optimizer did not consume its scheduled batch and learning rate")

    def after_update(self, step, lr, tokens, loss_tokens):
        self.updates.append({"step": step + 1, "lr": lr, "tokens": tokens, "loss_tokens": loss_tokens})

    def complete(self):
        if self.step is not None or len(self.admitted) != len(self.updates) or len(self.updates) != len(self.learning_rates):
            raise RuntimeError("HotpotQA stopped before completing the declared updates")

    def sampling(self):
        issued = Counter(step for step, _, _ in self.issued.values())
        returned = Counter(self.issued[sample][0] for sample in self.returned)
        steps = max(len(self.admitted), max(issued, default=-1) + 1)
        return [{"step": i + 1, "issued": issued[i], "returned": returned[i],
                 "admitted": self.admitted[i] if i < len(self.admitted) else 0} for i in range(steps)]
