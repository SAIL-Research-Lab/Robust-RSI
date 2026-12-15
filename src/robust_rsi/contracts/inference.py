"""The durable, private checkpoints of one paired inference stage."""

import re
from pathlib import Path

from .errors import ErrorCode, RunError
from .io import file_hash, read
from .models import SCHEMA_VERSION

PANELS = ("dev", "heldout")
PAIRED = "infer_pair"


def infer_role(operation):
    return "infer" if operation == PAIRED else operation


def panel_roles(mapping, panel):
    prefix = f"{panel}--"
    return {k.removeprefix(prefix): v for k, v in mapping.items() if k.startswith(prefix)}


def checkpoint_path(root, stage, panel):
    return root / stage.outputs[f"{panel}_checkpoint"]


def regular_file(root, relative):
    path = root / relative
    if path.resolve() != path or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Expected an ordinary inference artifact in the stage directory")
    return path


def checkpoint_record(root, stage, panel, witness, run_id, candidate_sha256, engine_id):
    if (witness["run_id"], witness["candidate_sha256"], witness["weights_path"]) != (
            run_id, candidate_sha256, stage.inputs["weights"]):
        raise ValueError("Checkpoint witness differs from the registered source")
    if (not re.fullmatch(r"[0-9a-f]{64}", witness["weights_sha256"])
            or not re.fullmatch(r"[0-9a-f]{32}", engine_id)):
        raise ValueError("Invalid weight or engine identity")
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "candidate_sha256": candidate_sha256,
        "stage": stage.name,
        "panel": panel,
        "weights_sha256": witness["weights_sha256"],
        "engine_id": engine_id,
        "artifacts": {
            role: {"path": path, "sha256": file_hash(regular_file(root, path))}
            for role, path in panel_roles(stage.outputs, panel).items()
        },
    }


def read_checkpoint(root: Path, stage, panel, run_id, candidate_sha256, *, witness=None):
    path = checkpoint_path(root, stage, panel)
    if not path.exists() and not path.is_symlink():
        return None
    try:
        record = read(regular_file(root, path.relative_to(root)))
        if witness is None:
            witness = read(root / stage.inputs["witness"])
        expected = checkpoint_record(root, stage, panel, witness, run_id, candidate_sha256, record["engine_id"])
        if record != expected:
            raise ValueError("Checkpoint digest or panel identity differs")
        return record
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RunError(ErrorCode.EVIDENCE_FAILED, stage.name, f"Invalid {panel} inference checkpoint") from exc
