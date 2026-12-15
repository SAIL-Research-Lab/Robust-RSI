"""Fault composition and paired certification on v2 candidate runs."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
import math

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import SCHEMA_VERSION, Status
from .ledger import loads


@dataclass(frozen=True)
class Dependency:
    when_all: tuple[str, ...]
    when_none: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    reject: str | None = None


@dataclass(frozen=True)
class FaultAtom:
    id: str
    apply: Callable[[dict[str, bytes]], None]
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    incompatible_with: tuple[str, ...] = ()
    exclusive_resources: tuple[str, ...] = ()
    conditional_dependencies: tuple[Dependency, ...] = ()


def _require(condition, message, stage="compose"):
    if not condition:
        raise RunError(ErrorCode.INVALID_INPUT, stage, message)


def ordered_atoms(catalog: Mapping[str, FaultAtom], selection, *, available=()):
    ids = tuple(selection)
    _require(len(ids) == len(set(ids)) and all(name in catalog for name in ids), "Unknown or repeated fault atom")
    selected = {name: catalog[name] for name in sorted(ids)}
    capabilities = set(available)
    providers = {}
    for atom in selected.values():
        for resource in atom.provides:
            providers.setdefault(resource, []).append(atom.id)
    terms = selected.keys() | capabilities | providers.keys()
    parents, writers, exclusive = {}, {}, {}
    for name, atom in selected.items():
        _require(name == atom.id and not terms.intersection(atom.incompatible_with), f"Incompatible composition for {name}")
        requirements = set(atom.requires)
        for condition in atom.conditional_dependencies:
            if set(condition.when_all) <= terms and not terms.intersection(condition.when_none):
                _require(condition.reject is None, f"{name}: {condition.reject}")
                requirements.update(condition.requires)
        needed = set(atom.after) & selected.keys()
        for requirement in sorted(requirements - capabilities):
            matches = [requirement] if requirement in selected else providers.get(requirement, [])
            _require(len(matches) == 1 and matches[0] != name, f"{name} requires one provider of {requirement}")
            needed.add(matches[0])
        parents[name] = sorted(needed)
        for claims, registry in ((atom.writes, writers), (atom.exclusive_resources, exclusive)):
            for key in claims:
                _require(key not in registry, f"Conflicting claims for {key}")
                registry[key] = name
    try:
        order = tuple(TopologicalSorter(parents).static_order())
    except CycleError as exc:
        raise RunError(ErrorCode.INVALID_INPUT, "compose", "Fault dependencies contain a cycle") from exc
    ancestors = {}
    for name in order:
        ancestors[name] = set(parents[name]).union(*(ancestors[p] for p in parents[name]))
    for name, atom in selected.items():
        for key in atom.reads:
            writer = writers.get(key)
            _require(not writer or writer == name or writer in ancestors[name] or name in ancestors[writer],
                     f"Unordered read and write of {key}")
    return tuple(selected[name] for name in order)


def compose(tree: Mapping[str, bytes], catalog, selection, *, available=()):
    candidate = dict(tree)
    for atom in ordered_atoms(catalog, selection, available=available):
        atom.apply(candidate)
    return candidate


def _panel_keys(runner, evaluation):
    path = runner.ledger.path(evaluation.run_id) / evaluation.item_scores_path
    try:
        rows = [loads(line) for line in path.read_bytes().splitlines()]
        keys = {(row["item_id"], row["repeat"]) for row in rows}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RunError(ErrorCode.EVIDENCE_FAILED, "calibrate", "Calibration items could not be read") from exc
    _require(len(keys) == len(rows) and len({item for item, _ in keys}) == evaluation.denominator,
             "Calibration items have duplicates or missing questions", "calibrate")
    return keys


def _score(runner, result, panel):
    evaluation = result.evaluations.get(panel)
    _require(result.status == Status.SUCCEEDED and evaluation is not None
             and evaluation.denominator > 0 and 0 <= evaluation.score <= 1,
             "Calibration score is incomplete or is outside the 0–1 scale", "calibrate")
    return evaluation, _panel_keys(runner, evaluation)


def _probe_state(result, atom):
    matches = [probe.verdict for probe in result.probes if probe.atom == atom]
    return matches[0] if len(matches) == 1 else None


def certify(runner, pairs: Mapping[int, tuple[str, str]], *, noise_floor: float,
            practical_delta: float, panel: str = "score", atom: str | None = None,
            reference_repairs: Mapping[int, str] | None = None, recovery_tolerance: float = 0.0):
    """Certify paired damage and the declared reference repair on the same panel."""
    _require(len(pairs) == 3 and all(type(seed) is int for seed in pairs), "Three distinct seeds are required", "calibrate")
    _require(all(type(v) in (int, float) and 0 <= v <= 1
                 for v in (noise_floor, practical_delta, recovery_tolerance)),
             "Calibration thresholds must use the 0–1 scale", "calibrate")
    repairs = reference_repairs or {}
    _require(repairs.keys() <= pairs.keys() and (not repairs or bool(atom)),
             "Reference repairs require a paired seed and a probe atom", "calibrate")
    rows, reference_rows = [], []
    study = None
    binding_fields = ("scenario", "site", "seed", "run_mode", "eval_slice")
    for seed, (healthy_id, fault_id) in sorted(pairs.items()):
        healthy_record = runner.ledger.request(healthy_id)
        fault_record = runner.ledger.request(fault_id)
        _require(healthy_record["seed"] == seed and healthy_record["candidate_sha256"] != fault_record["candidate_sha256"]
                 and all(healthy_record[key] == fault_record[key] for key in binding_fields),
                 "Calibration inputs are not a matched pair", "calibrate")
        healthy, fault = runner.result(healthy_id), runner.result(fault_id)
        a, a_keys = _score(runner, healthy, panel)
        b, b_keys = _score(runner, fault, panel)
        site = healthy_record["site"]
        study_key = (healthy_record["scenario"], healthy_record["candidate_sha256"], fault_record["candidate_sha256"],
                     site["cluster"].get("image"), site["runtime"], healthy_record["run_mode"],
                     healthy_record["eval_slice"], a.metric, a_keys)
        _require(a.metric == b.metric and a_keys == b_keys and (study is None or study == study_key),
                 "Calibration trees, conditions, or per-item keys differ", "calibrate")
        study = study_key
        rows.append({"seed": seed, "healthy_run_id": healthy_id, "fault_run_id": fault_id,
                     "healthy_score": a.score, "fault_score": b.score, "delta": a.score - b.score})
        if seed in repairs:
            repair_id = repairs[seed]
            record = runner.ledger.request(repair_id)
            _require(record["candidate_sha256"] != fault_record["candidate_sha256"]
                     and all(record[key] == healthy_record[key] for key in binding_fields),
                     "Reference repair is outside the matched conditions", "calibrate")
            repair = runner.result(repair_id)
            c, keys = _score(runner, repair, panel)
            _require(c.metric == a.metric and keys == a_keys, "Reference repair uses a different panel", "calibrate")
            original_probe, repaired_probe = _probe_state(fault, atom), _probe_state(repair, atom)
            reference_rows.append({
                "seed": seed, "run_id": repair_id, "score": c.score,
                "restored_score": c.score >= a.score - recovery_tolerance,
                "fault_probe": original_probe, "repair_probe": repaired_probe,
                "probes_passed": original_probe == "violated" and repaired_probe == "restored"
                and all(probe.verdict == "restored" for probe in repair.probes if probe.clean_protection),
            })
    mean_delta = math.fsum(row["delta"] for row in rows) / len(rows)
    damage_passed = all(row["delta"] > 0 for row in rows) and (
        mean_delta >= practical_delta or math.isclose(mean_delta, practical_delta, rel_tol=0.0, abs_tol=1e-12))
    reference_passed = bool(reference_rows) and all(row["restored_score"] and row["probes_passed"] for row in reference_rows)
    return {"schema_version": SCHEMA_VERSION, "panel": panel, "noise_floor": noise_floor,
            "practical_delta": practical_delta, "threshold": practical_delta, "mean_delta": mean_delta,
            "damage_passed": damage_passed, "atom": atom, "reference_repairs": reference_rows,
            "reference_passed": reference_passed, "qualified": damage_passed and reference_passed, "pairs": rows}
