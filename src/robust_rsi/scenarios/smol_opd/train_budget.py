"""Meter the requested updates over the fixed OPD sampling windows."""

from robust_rsi.contracts.errors import ErrorCode, RunError

from .train_view import MAX_ACTION_TOKENS, MICROBATCH_ROWS, MICROBATCHES, ROWS_PER_UPDATE


class FirstActionBudget:
    def __init__(self, rows, *, max_steps, stage):
        self.order = tuple(row["task_id"] for row in rows)
        self.max_steps = max_steps
        self.stage = stage
        self.updates = 0
        self.samples_attempted = 0
        self.generated = 0
        self.train_tokens = 0
        self.microbatches = 0
        self.rollout_started = self.update_started = False

    def check_configuration(self, args):
        if (args.max_steps, args.per_device_train_batch_size, args.gradient_accumulation_steps,
            args.max_completion_length, args.max_tool_calling_iterations) != (
                self.max_steps, MICROBATCH_ROWS, MICROBATCHES, MAX_ACTION_TOKENS, 0):
            raise RunError(ErrorCode.EXECUTION_FAILED, self.stage, "Trainer configuration differs from the OPD plan")

    def _check_step(self, step):
        if step >= self.max_steps:
            raise RunError(ErrorCode.CANDIDATE_FAILED, self.stage, "OPD training exceeds its update budget")
        if step != self.updates:
            raise RunError(ErrorCode.EXECUTION_FAILED, self.stage, "Unexpected optimizer step")

    def before_generation(self, step, task_ids):
        self._check_step(step)
        start = step * ROWS_PER_UPDATE % len(self.order)
        if self.rollout_started or tuple(task_ids) != self.order[start:start + ROWS_PER_UPDATE]:
            raise RunError(ErrorCode.EXECUTION_FAILED, self.stage, "Unexpected first-action sampling window")
        self.rollout_started = True
        self.samples_attempted += len(task_ids)

    def after_generation(self, lengths):
        if len(lengths) != ROWS_PER_UPDATE or any(not 1 <= n <= MAX_ACTION_TOKENS for n in lengths):
            raise RunError(ErrorCode.EXECUTION_FAILED, self.stage, "Incomplete first-action window")
        self.generated += len(lengths)
        self.train_tokens += sum(lengths)

    def before_microbatch(self, step, rows):
        self._check_step(step)
        if (rows != MICROBATCH_ROWS or self.microbatches >= (step + 1) * MICROBATCHES
                or self.generated != (step + 1) * ROWS_PER_UPDATE):
            raise RunError(ErrorCode.EXECUTION_FAILED, self.stage, "Unexpected OPD microbatch")

    def before_update(self, step):
        self._check_step(step)
        if self.update_started or self.microbatches != (step + 1) * MICROBATCHES:
            raise RunError(ErrorCode.EXECUTION_FAILED, self.stage, "Optimizer lacks a complete OPD window")
        self.update_started = True

    def after_update(self, step):
        if not self.update_started or step != self.updates + 1:
            raise RunError(ErrorCode.EXECUTION_FAILED, self.stage, "OPD optimizer did not complete its update")
        self.updates = step
        self.rollout_started = self.update_started = False

    def assert_complete(self):
        slots = self.max_steps * ROWS_PER_UPDATE
        if (self.updates, self.samples_attempted, self.generated, self.microbatches) != (
                self.max_steps, slots, slots, self.max_steps * MICROBATCHES):
            raise RunError(ErrorCode.CANDIDATE_FAILED, self.stage, "OPD training ended before completing its budget")
