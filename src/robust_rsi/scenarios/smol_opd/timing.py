"""Aggregate OPD durations without recording prompts, tool requests or answers."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from threading import Lock
from time import perf_counter


@dataclass
class Sample:
    calls: int = 0
    seconds_sum: float = 0.0
    seconds_max: float = 0.0
    active: int = 0
    peak: int = 0

    def add(self, seconds):
        self.calls += 1
        self.seconds_sum += seconds
        self.seconds_max = max(self.seconds_max, seconds)


class Timings:
    def __init__(self, *names):
        self.lock = Lock()
        self.samples = {name: Sample() for name in names}

    def add(self, name, seconds):
        with self.lock:
            self.samples[name].add(seconds)

    @contextmanager
    def measure(self, name):
        sample = self.samples[name]
        with self.lock:
            sample.active += 1
            sample.peak = max(sample.peak, sample.active)
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            with self.lock:
                sample.add(elapsed)
                sample.active -= 1

    def snapshot(self):
        with self.lock:
            return {name: asdict(sample) for name, sample in self.samples.items()}
