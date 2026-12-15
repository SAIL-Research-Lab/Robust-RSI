"""Cap active Python namespaces independently of the number of model episodes."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
from threading import BoundedSemaphore, Lock
from time import perf_counter

from robust_rsi.contracts.errors import ErrorCode, RunError

from .timing import Timings

EPISODE_WORKERS = 64
TOOL_SLOTS = 12
RESIDENT_ENV = "RSI_OPD_RESIDENT_SESSIONS"


def resident_limit(stage):
    value = os.environ.get(RESIDENT_ENV, "48")
    if value not in ("32", "48"):
        raise RunError(ErrorCode.INVALID_INPUT, stage, f"{RESIDENT_ENV} must be 32 or 48")
    return int(value)


class NamespaceSlots:
    def __init__(self, limit, resident=None):
        self.semaphore = BoundedSemaphore(resident if resident is not None else limit)
        self.executors = BoundedSemaphore(limit)
        self.in_use = ContextVar("has_sandbox_slot", default=False)
        self.lock = Lock()
        self.active, self.peak = 0, 0
        self.running, self.peak_running = 0, 0
        self.timing = Timings("resident_slot_wait", "tool_slot_wait", "tool_service_roundtrip",
                              "model_http_roundtrip", "episode_executor_queue", "episode_worker")

    def enter(self):
        if self.in_use.get():
            return
        start = perf_counter()
        self.semaphore.acquire()
        self.timing.add("resident_slot_wait", perf_counter() - start)
        self.in_use.set(True)
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    @contextmanager
    def tool(self):
        self.enter()
        start = perf_counter()
        with self.executors:
            self.timing.add("tool_slot_wait", perf_counter() - start)
            with self.lock:
                self.running += 1
                self.peak_running = max(self.peak_running, self.running)
            try:
                yield
            finally:
                with self.lock:
                    self.running -= 1

    @contextmanager
    def episode(self):
        token = self.in_use.set(False)
        try:
            yield
        finally:
            occupied = self.in_use.get()
            self.in_use.reset(token)
            if occupied:
                with self.lock:
                    self.active -= 1
                self.semaphore.release()

    def snapshot(self):
        durations = self.timing.snapshot()
        with self.lock:
            return {
                "durations": durations,
                "peaks": {"resident": self.peak, "tool_slots": self.peak_running,
                          "workers": durations["episode_worker"]["peak"]},
                "active_after": {"resident": self.active, "tool_slots": self.running,
                                 "workers": durations["episode_worker"]["active"]},
            }
