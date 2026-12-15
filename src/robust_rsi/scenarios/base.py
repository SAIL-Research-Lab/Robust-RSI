"""Installed scenario plugin protocol."""

from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol, TypeVar

from ..contracts.errors import ErrorCode, RunError
from ..contracts.models import Context, Evaluation, Panel, Probe, Stage, Submission, TrainOutput, TrainWitness

Loaded = TypeVar("Loaded")


class ScenarioPlugin(Protocol[Loaded]):
    """Installed research hooks; a plugin may delegate to helpers in its own package."""

    def plan(self, request: Submission) -> list[Stage]: ...
    def train(self, ctx: Context) -> TrainOutput: ...
    def load_for_infer(self, ctx: Context, weights: Path) -> Loaded: ...
    def infer(self, ctx: Context, panel: Panel, loaded: Loaded, predictions: Path) -> None: ...
    def score(self, ctx: Context, panel: Panel, predictions: Path, items: Path) -> Evaluation: ...
    def probe(self, ctx: Context, witness: TrainWitness) -> list[Probe]: ...


class SharedInferenceScenario(ScenarioPlugin[Loaded], Protocol[Loaded]):
    """Opt in to two panels on one loaded engine. The runtime owns its lifetime."""

    shared_inference: bool

    def infer_panel(self, ctx: Context, panel: Panel, loaded: Loaded, predictions: Path) -> None: ...
    def close_inference(self, loaded: Loaded) -> None: ...


def load_plugin(name: str) -> ScenarioPlugin:
    """Instantiate one installed plugin by its public entry-point name."""
    matches = entry_points(group="robust_rsi.scenarios", name=name)
    if len(matches) != 1:
        raise RunError(
            ErrorCode.INVALID_INPUT, "preflight",
            f"Expected one installed scenario named {name!r}, found {len(matches)}",
        )
    (entry,) = matches
    try:
        return entry.load()()
    except RunError:
        raise
    except Exception as exc:
        raise RunError(ErrorCode.UNAVAILABLE, "preflight", f"Cannot load scenario {name!r}") from exc
