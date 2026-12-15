"""Example binding to an existing scheduler. Supply your own site_queue module."""

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Status

STATES = {
    "pending": Status.QUEUED,
    "active": Status.RUNNING,
    "done": Status.SUCCEEDED,
    "error": Status.FAILED,
    "stopped": Status.CANCELLED,
}


def factory(config):
    from site_queue import connect  # Supplied by the cluster operator.

    return ExampleCluster(connect(config["profile"]), config["state"])


class ExampleCluster:
    def __init__(self, queue, state):
        self.queue = queue
        self.state = state

    def preflight(self, pool, request, stage):
        self.queue.validate(pool, request.scenario, stage.inputs, stage.gpu,
                            stage.cpu, stage.ram_bytes)

    def lookup(self, pool, run_id, stage_name):
        return self.queue.latest(pool, run_id, stage_name)

    def submit(self, pool, run_id, stage):
        # The scheduler supplies the working environment and shared state mount.
        argv = ["python", "-m", "robust_rsi.runtime.worker", "--state", self.state,
                "--run-id", run_id, "--stage", stage.name]
        try:
            return self.queue.enqueue(pool, run_id, stage.name, argv, gpu=stage.gpu,
                                      cpu=stage.cpu, memory=stage.ram_bytes,
                                      timeout=stage.wall_seconds)
        except TimeoutError as exc:
            raise RunError(ErrorCode.SUBMIT_UNKNOWN, stage.name,
                           "Reconcile with the scheduler before retrying") from exc

    def status(self, native_handle):
        return STATES[self.queue.status(native_handle)]

    def result(self, native_handle):
        # The scheduler preserves the structured worker receipt for this attempt.
        receipt = self.queue.receipt(native_handle)
        if "error" in receipt:
            error = receipt["error"]
            raise RunError(ErrorCode(error["code"]), error["stage"], error["message"])
        return receipt["outputs"]

    def cancel(self, native_handle):
        self.queue.cancel(native_handle)
