"""Maintainer results and normalization against frozen healthy runs."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.inference import PAIRED, PANELS, read_checkpoint
from robust_rsi.contracts.models import (
    ComputeLedger, Error, Evaluation, Probe, Result, SCHEMA_VERSION, Status, TrainWitness, from_dict, to_dict,
)
from .ledger import atomic, read


def _ratio(value, baseline):
    return value / baseline if value is not None and baseline is not None and baseline > 0 else None


def bind_compute(request, site):
    """Freeze the selected healthy row at registration, outside the Agent view."""
    config = site.get("compute")
    if not config or "healthy_references" not in config:
        return site
    try:
        catalog = read(Path(config["healthy_references"]))
        if catalog["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Expected a v2 healthy reference catalog")
        scenarios = catalog["scenarios"]
        if not isinstance(scenarios, Mapping):
            raise ValueError("Expected a scenario map")
        seat = scenarios.get(request.scenario)
        if seat is None:
            return site | {"compute": None}
        unit = seat["work_unit"]
        if unit not in {"updates", "train_tokens"}:
            raise ValueError("Unknown frozen work unit")
        seeds = seat["seeds"]
        if not isinstance(seeds, Mapping):
            raise ValueError("Expected a seed map")
        row = seeds.get(str(request.seed))
        reference = None
        if row is not None:
            if (row["scenario"], row["seed"]) != (request.scenario, request.seed):
                raise ValueError("Healthy reference belongs to a different scenario or seed")
            reference = {key: row.get(key) for key in (
                "run_id", "updates", "train_tokens", "train_gpu_seconds", "samples_attempted", "gpu_timing",
            )}
        selected = {
            "work_unit": unit,
            "reference_release": catalog["release_sha256"],
            "reference": reference,
            "gpu_timing": (config.get("gpu_timing") or {}).get(request.scenario),
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RunError(ErrorCode.INVALID_INPUT, "preflight", "Invalid frozen healthy reference catalog") from exc
    return site | {"compute": selected}


def _compute(request, witness):
    config = request["site"].get("compute")
    if not config:
        return None
    unit, reference = config["work_unit"], config.get("reference")
    result = ComputeLedger(unit, reference["run_id"] if reference is not None else None)
    if witness is None or reference is None:
        return result
    timing = config.get("gpu_timing")
    if (timing and timing == reference.get("gpu_timing") and witness.train_gpu_seconds > 0
            and timing["image"] == request["site"]["cluster"].get("image")
            and any(stage["operation"] == "train" and stage["gpu"] == timing["gpu_count"]
                    for stage in request["stages"])):
        result.c_gpu_seconds = _ratio(witness.train_gpu_seconds, reference.get("train_gpu_seconds"))
    result.c_work = _ratio(getattr(witness, unit), reference.get(unit))
    result.c_attempts = _ratio(witness.samples_attempted, reference.get("samples_attempted"))
    return result


def stage_evidence(run, stage):
    paths = stage.outputs
    try:
        if stage.operation == "train":
            return from_dict(TrainWitness, read(run / paths["witness"]))
        if stage.operation == "score":
            return from_dict(Evaluation, read(run / paths["evaluation"]))
        if stage.operation == "probe":
            return [from_dict(Probe, item) for item in read(run / paths["probes"])["probes"]]
        if stage.operation == PAIRED:
            request = read(run / "request.json")
            for panel in PANELS:
                if read_checkpoint(run, stage, panel, run.name, request["candidate_sha256"]) is None:
                    raise ValueError("Missing inference checkpoint")
        if stage.operation == "gc":
            gc = read(run / paths["gc"])
            if (gc["schema_version"] != SCHEMA_VERSION or gc["run_id"] != run.name
                    or type(gc["deleted"]) is not bool):
                raise ValueError("Invalid collection receipt")
            return gc["deleted"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RunError(ErrorCode.EVIDENCE_FAILED, stage.name, "Published stage evidence could not be read") from exc


def materialize(ledger, run_id, request, stages, events, status, error=None):
    run = ledger.path(run_id)
    result = Result(run_id, request["candidate_sha256"], status, parent_run_id=request.get("parent_run_id"),
                    note_path=request.get("note_path"), error=error)
    handles = dict.fromkeys(row["native_handle"] for row in ledger.events(run_id) if row["native_handle"] is not None)
    result.native_handle = next(reversed(handles), None)
    for event in events.values():
        if event["status"] != Status.SUCCEEDED:
            continue
        stage = stages[event["stage"]]
        value = stage_evidence(run, stage)
        if stage.operation == "train":
            result.train_witness = value
        elif stage.operation == "score":
            result.evaluations[stage.panel] = value
        elif stage.operation == "probe":
            result.probes.extend(value)
        elif stage.operation == "gc":
            result.weights_gc_verified = value
    if (status == Status.SUCCEEDED and result.train_witness and not result.weights_gc_verified
            and any(stage.operation == "gc" for stage in stages.values())):
        result.status = Status.FAILED
        result.error = Error(ErrorCode.EVIDENCE_FAILED, "gc", "No verified removal of the published weights")
    result.compute = _compute(request, result.train_witness)
    atomic(run / "result.json", to_dict(result))
    return result


def read_result(ledger, run_id):
    request = ledger.request(run_id)
    own = from_dict(Result, read(ledger.path(run_id) / "result.json"))
    source = request.get("reused_from")
    if source is None:
        return own
    original = read_result(ledger, source)
    compute = original.compute
    if compute is not None:
        compute = replace(compute, c_work=None if compute.c_work is None else 0.0,
                          c_gpu_seconds=None if compute.c_gpu_seconds is None else 0.0,
                          c_attempts=None if compute.c_attempts is None else 0.0)
    return replace(original, run_id=run_id, parent_run_id=own.parent_run_id,
                   reused_from=source, note_path=own.note_path, native_handle=None, compute=compute)
