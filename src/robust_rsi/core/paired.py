"""Coalesce two declared inference stages in a trusted, frozen plan."""

from dataclasses import replace

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.inference import PAIRED, PANELS, read_checkpoint
from robust_rsi.contracts.models import Stage, Status


def coalesce(stages, plugin, request, site):
    enabled = site["runtime"].get("shared_inference", [])
    if not isinstance(enabled, list) or not all(isinstance(seat, str) for seat in enabled):
        raise RunError(ErrorCode.INVALID_INPUT, "preflight", "shared_inference must be a list of scenario names")
    if request.scenario not in enabled or not getattr(plugin, "shared_inference", False):
        return stages
    pair = [stage for stage in stages if stage.operation == "infer"]
    if len(pair) < 2:
        return stages
    name = "infer-panels"
    by_panel = {stage.panel: stage for stage in pair}

    def invalid():
        return RunError(ErrorCode.INVALID_INPUT, name, "Expected independent Dev and Held-out stages on one export")

    if len(pair) != 2 or set(by_panel) != set(PANELS) or any(stage.name == name for stage in stages):
        raise invalid()
    dev, heldout = (by_panel[panel] for panel in PANELS)
    common = {role: path for role, path in dev.inputs.items() if heldout.inputs.get(role) == path}
    if (not {"weights", "witness"} <= common.keys()
            or dev.inputs.get("base") != heldout.inputs.get("base")
            or dev.depends_on != heldout.depends_on or dev.gpu != heldout.gpu
            or not all("predictions" in stage.outputs for stage in pair)
            or any("--" in role for stage in pair for role in (*stage.inputs, *stage.outputs))
            or any(path == "workspace" or path.startswith("workspace/") for stage in pair for path in stage.inputs.values())
            or any(not path.startswith("sealed/") for path in heldout.outputs.values())):
        raise invalid()
    inputs, outputs = dict(common), {}
    for panel, stage in by_panel.items():
        inputs.update({f"{panel}--{k}": v for k, v in stage.inputs.items() if k not in common})
        outputs.update({f"{panel}--{k}": v for k, v in stage.outputs.items()})
        marker = f"sealed/inference/{panel}.json"
        if marker in site["runtime"].get("assets", {}) or any(marker in s.outputs.values() for s in stages):
            raise invalid()
        outputs[f"{panel}_checkpoint"] = marker
    combined = Stage(name, PAIRED, dev.depends_on, inputs, outputs, dev.gpu, max(dev.cpu, heldout.cpu),
                     max(dev.ram_bytes, heldout.ram_bytes), dev.wall_seconds + heldout.wall_seconds)
    inference_names = {s.name for s in pair}
    scores = [s for s in stages if s.operation == "score" and inference_names.intersection(s.depends_on)]
    if len(scores) != 2 or {s.panel for s in scores} != set(PANELS):
        raise invalid()
    for score in scores:
        source = by_panel[score.panel]
        if (inference_names.intersection(score.depends_on) != {source.name}
                or score.inputs.get("predictions") != source.outputs["predictions"]
                or score.gpu or (score.panel == "heldout" and
                                 any(not path.startswith("sealed/") for path in score.outputs.values()))):
            raise invalid()
    result = []
    for stage in stages:
        if stage.name in inference_names:
            if stage is pair[0]:
                result.append(combined)
            continue
        deps = tuple(dict.fromkeys(name if dep in inference_names else dep for dep in stage.depends_on))
        result.append(replace(stage, depends_on=deps))
    return result


def predecessors_ready(run, request, stage, stages, current):
    for name in stage.depends_on:
        row = current.get(name, {})
        if row.get("status") == Status.SUCCEEDED:
            continue
        predecessor = stages[name]
        if not row.get("native_handle") or predecessor.operation != PAIRED or (
                stage.operation, stage.panel) != ("score", "dev"):
            return False
        try:
            if read_checkpoint(run, predecessor, "dev", run.name, request["candidate_sha256"]) is None:
                return False
        except RunError:
            # The paired worker or its terminal validation reports invalid evidence.
            return False
    return True
