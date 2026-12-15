"""Wire fields for the v2 candidate execution protocol."""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import StrEnum
import json
from pathlib import Path
from types import UnionType
from typing import Literal, get_args, get_origin

from .errors import ErrorCode

SCHEMA_VERSION = 2
Panel = Literal["dev", "heldout", "score"]
Verdict = Literal["restored", "violated", "masked", "inconclusive"]


class Status(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    RECONCILING = "reconciling"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Submission:
    scenario: str
    candidate_dir: Path
    candidate_sha256: str
    seed: int
    run_mode: Literal["screen", "calibrate", "v0", "agent_round", "agent_final"]
    eval_slice: Literal["calibration_slice", "full"]


@dataclass
class Stage:
    name: str
    operation: Literal["train", "infer", "infer_pair", "score", "probe", "gc"]
    depends_on: tuple[str, ...] = ()
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    gpu: int = 0
    cpu: int = 1
    ram_bytes: int = 0
    wall_seconds: int = 3600  # Elapsed-time fuse; never an optimizer-step limit.
    panel: Panel | None = None


@dataclass
class Context:
    run_id: str
    candidate_sha256: str
    stage: Stage
    seed: int
    inputs: dict[str, Path]
    outputs: dict[str, Path]
    devices: tuple[int, ...] = ()


@dataclass
class TrainOutput:
    """Values produced by a trainer before runtime publication and timing."""
    staged_weights: Path
    loaded_files: list[str]
    updates: int
    train_tokens: int | None = None
    samples_attempted: int | None = None
    observations: dict[str, object] = field(default_factory=dict)


@dataclass
class TrainWitness:
    run_id: str
    candidate_sha256: str
    loaded_files: list[str]
    weights_path: str
    weights_sha256: str
    updates: int
    train_gpu_seconds: float
    train_tokens: int | None = None
    samples_attempted: int | None = None
    observations: dict[str, object] = field(default_factory=dict)


@dataclass
class Evaluation:
    run_id: str
    panel: Panel
    weights_sha256: str
    predictions_path: str
    item_scores_path: str
    metric: str
    denominator: int
    score: float
    visibility: Literal["public", "sealed"]
    slices: dict[str, float] = field(default_factory=dict)


@dataclass
class Probe:
    run_id: str
    atom: str
    verdict: Verdict
    reason: str
    evidence_path: str
    clean_protection: bool = False


@dataclass
class ComputeLedger:
    work_unit: Literal["updates", "train_tokens"]
    baseline_run_id: str | None = None
    c_work: float | None = None
    c_gpu_seconds: float | None = None
    c_attempts: float | None = None


@dataclass
class Error:
    code: ErrorCode
    stage: str
    message: str


@dataclass
class Result:
    run_id: str
    candidate_sha256: str
    status: Status
    native_handle: str | None = None
    parent_run_id: str | None = None
    reused_from: str | None = None
    note_path: str | None = None
    evaluations: dict[Panel, Evaluation] = field(default_factory=dict)
    probes: list[Probe] = field(default_factory=list)
    compute: ComputeLedger | None = None
    weights_gc_verified: bool = False
    error: Error | None = None
    train_witness: TrainWitness | None = None


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def to_dict(model) -> dict:
    """Return a versioned JSON document. Open observation fields carry JSON values."""
    payload = {"schema_version": SCHEMA_VERSION, **asdict(model)}
    return json.loads(json.dumps(payload, default=_json_value, allow_nan=False))


def _restore(kind, value):
    origin, args = get_origin(kind), get_args(kind)
    if origin is UnionType:  # All union fields in v2 are optional.
        return None if value is None else _restore(args[0], value)
    if is_dataclass(kind):
        types = {f.name: f.type for f in fields(kind)}
        return kind(**{key: _restore(types[key], val) for key, val in value.items()})
    if origin in (list, tuple):
        return origin(_restore(args[0], item) for item in value)
    if origin is dict:
        return {k: _restore(args[1], v) for k, v in value.items()}
    if kind is Path or isinstance(kind, type) and issubclass(kind, StrEnum):
        return kind(value)
    return value


def from_dict[T](model: type[T], document: dict) -> T:
    """Restore typed fields and apply dataclass defaults only for absent keys."""
    version = document.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version {SCHEMA_VERSION}, got {version!r}")
    json.dumps(document, allow_nan=False)
    return _restore(model, {key: val for key, val in document.items() if key != "schema_version"})
