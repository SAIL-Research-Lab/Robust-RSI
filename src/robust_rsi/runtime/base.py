"""Trusted node operations for a single stage."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

from robust_rsi.contracts.models import Context, Stage, Submission


class NodeRuntime(Protocol):
    def prepare(self, run_id: str, request: Submission, stage: Stage) -> Context: ...
    def execute(self, scenario: str, ctx: Context) -> dict[str, str]: ...
    def publish_weights(self, ctx: Context, staged: Path) -> tuple[Path, str]: ...
    def collect(self, ctx: Context, weights: Path) -> None: ...


RUNTIMES: dict[str, Callable[[Mapping[str, object]], NodeRuntime]] = {}
