"""Trusted stage entrypoint and the role-scoped Local CPU runtime."""

import argparse
from contextlib import redirect_stdout
from importlib.metadata import entry_points
import json
import math
import os
import stat
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

from robust_rsi.contracts.io import loads
from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.inference import PAIRED
from robust_rsi.contracts.models import (
    Context, Error, Evaluation, SCHEMA_VERSION, Stage, Submission, TrainOutput, TrainWitness, from_dict, to_dict,
)
from .base import RUNTIMES
from .paired import PairProgress, infer_in_guest
from .weights import collect, publish, verify_reload

_GUEST_RUN = Path("/rsi-run")
_SUBMISSION_FIELDS = ("scenario", "candidate_dir", "candidate_sha256", "seed", "run_mode", "eval_slice")


def _installed(group, name):
    entries = entry_points(group=group, name=name)
    if len(entries) != 1:
        raise RunError(ErrorCode.UNAVAILABLE, "worker", f"Expected one installed {group} entry for {name}")
    (entry,) = entries
    return entry.load()


def _write_staged(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def read_guest_reply(work):
    path = work / ".reply.json"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return {}
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Expected a regular guest receipt")
        return loads(stream.read())


def _item_keys(path, field, stage):
    keys = set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if (not isinstance(row, dict) or row.get("schema_version") != SCHEMA_VERSION
                or not isinstance(row.get("item_id"), str) or type(row.get("repeat")) is not int
                or row["repeat"] < 0):
            raise RunError(ErrorCode.EVIDENCE_FAILED, stage, "Malformed prediction or scoring row")
        value = row.get(field)
        valid = isinstance(value, str) if field == "text" else (
            type(value) is int or type(value) is float and math.isfinite(value)
        )
        if not valid:
            raise RunError(ErrorCode.EVIDENCE_FAILED, stage, "Malformed prediction or scoring row")
        key = (row["item_id"], row["repeat"])
        if key in keys:
            raise RunError(ErrorCode.EVIDENCE_FAILED, stage, "Repeated prediction or scoring key")
        keys.add(key)
    if not keys:
        raise RunError(ErrorCode.EVIDENCE_FAILED, stage, "Empty score or prediction panel")
    return keys


def _dispatch(scenario, ctx):
    plugin = _installed("robust_rsi.scenarios", scenario)()
    stage, inputs, outputs = ctx.stage, ctx.inputs, ctx.outputs
    if stage.operation == "train":
        try:
            return {"train": to_dict(plugin.train(ctx))}
        except RunError:
            raise
        except Exception as exc:
            raise RunError(ErrorCode.CANDIDATE_FAILED, stage.name, str(exc)) from exc

    if stage.operation == PAIRED:
        return infer_in_guest(plugin, ctx, _GUEST_RUN, _item_keys)
    witness = from_dict(TrainWitness, json.loads(inputs["witness"].read_bytes()))
    if stage.operation == "infer":
        weights = inputs["weights"]
        verify_reload(weights, witness.weights_sha256)
        loaded = plugin.load_for_infer(ctx, weights)
        plugin.infer(ctx, stage.panel, loaded, outputs["predictions"])
        _item_keys(outputs["predictions"], "text", stage.name)
        return {"reloaded_weights_sha256": witness.weights_sha256}
    if stage.operation == "score":
        evaluation = plugin.score(ctx, stage.panel, inputs["predictions"], outputs["items"])
        if (not isinstance(evaluation, Evaluation) or evaluation.run_id != ctx.run_id
                or evaluation.panel != stage.panel or evaluation.weights_sha256 != witness.weights_sha256
                or evaluation.predictions_path != inputs["predictions"].relative_to(_GUEST_RUN).as_posix()
                or evaluation.item_scores_path != outputs["items"].relative_to(_GUEST_RUN).as_posix()
                or evaluation.denominator < 1 or stage.panel == "heldout" and evaluation.visibility != "sealed"):
            raise RunError(ErrorCode.EVIDENCE_FAILED, stage.name, "Evaluation differs from its frozen inputs")
        if _item_keys(inputs["predictions"], "text", stage.name) != _item_keys(outputs["items"], "value", stage.name):
            raise RunError(ErrorCode.EVIDENCE_FAILED, stage.name, "Predictions and item scores have different coverage")
        _write_staged(outputs["evaluation"], to_dict(evaluation))
    elif stage.operation == "probe":
        probes = plugin.probe(ctx, witness)
        for probe in probes:
            rel = Path(probe.evidence_path)
            if (probe.run_id != ctx.run_id or not rel.is_relative_to("sealed/probe_evidence")
                    or ".." in rel.parts or not (_GUEST_RUN / rel).is_file()):
                raise RunError(ErrorCode.EVIDENCE_FAILED, stage.name, "Probe evidence must be sealed")
        _write_staged(outputs["probes"], {"schema_version": SCHEMA_VERSION, "probes": [to_dict(p) for p in probes]})
    return {}


class LocalRuntime:
    def __init__(self, config):
        self.runs = Path(config["state"]) / "runs"
        self.assets = {name: Path(path) for name, path in config.get("assets", {}).items()}

    def prepare(self, run_id, request, stage):
        base = self.runs / run_id
        return Context(run_id, request.candidate_sha256, stage, request.seed,
                       {name: self.assets.get(value, base / value) for name, value in stage.inputs.items()},
                       {name: base / value for name, value in stage.outputs.items()})

    def _sandbox(self, scenario, ctx, work, progress=None):
        base = self.runs / ctx.run_id
        projected = {}
        mounts = []
        for role, path in ctx.inputs.items():
            if not path.exists():
                raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, f"Missing input role {role}")
            target = (_GUEST_RUN / path.relative_to(base) if path.is_relative_to(base)
                      else Path("/rsi-assets") / role)
            projected[role] = target
            mounts.extend(("--ro-bind", str(path.resolve()), str(target)))
        outputs = {key: _GUEST_RUN / path.relative_to(base) for key, path in ctx.outputs.items()}
        for path in outputs.values():
            (work / path.relative_to(_GUEST_RUN)).parent.mkdir(parents=True, exist_ok=True)

        context = Context(ctx.run_id, ctx.candidate_sha256, ctx.stage, ctx.seed, projected, outputs)
        _write_staged(work / ".context.json", to_dict(context))
        command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                   "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", "/usr", "/usr",
                   "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                   "--symlink", "usr/lib64", "/lib64"]
        prefixes = dict.fromkeys((Path(sys.base_prefix), Path(sys.prefix)))
        for path in prefixes:
            if not path.is_relative_to("/usr"):
                command.extend(("--ro-bind", str(path), str(path)))
        command.extend(("--bind", str(work), str(_GUEST_RUN), *mounts, "--chdir", str(_GUEST_RUN),
                        "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin:/bin",
                        "--setenv", "CUDA_VISIBLE_DEVICES", "", "--", sys.executable, "-IB",
                        "-m", __name__, "--guest", scenario))
        finished = (progress.run_guest(command) if progress is not None else
                    subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stderr))
        reply = read_guest_reply(work)
        if "error" in reply:
            error = from_dict(Error, reply["error"])
            raise RunError(error.code, error.stage, error.message)
        if finished.returncode or reply.get("schema_version") != SCHEMA_VERSION:
            raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, "Bubblewrap worker did not complete")
        return reply

    def publish_weights(self, ctx, staged):
        return publish(staged, ctx.outputs["weights"])

    def collect(self, ctx, weights):
        collect(weights, managed_root=self.runs / ctx.run_id)

    def _train(self, ctx, reply, work, base):
        train = from_dict(TrainOutput, reply["train"])
        path = train.staged_weights.relative_to(_GUEST_RUN)
        if not path.parts or ".." in path.parts:
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Weights must come from stage scratch")
        if (type(train.updates) is not int or train.updates < 0 or
                any(type(value) is not int or value < 0 for value in
                    (train.train_tokens, train.samples_attempted) if value is not None)):
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Invalid measured training counts")
        workspace = base / "workspace"
        if any(not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts
               or not (workspace / name).is_file() for name in train.loaded_files):
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Loaded file is outside the frozen tree")
        staged_weights = work / path
        if not staged_weights.resolve().is_relative_to(work):
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Weights escaped stage scratch")
        witness_path = work / ctx.outputs["witness"].relative_to(base)
        if not witness_path.parent.resolve().is_relative_to(work) or witness_path.exists() or witness_path.is_symlink():
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Invalid staged witness destination")
        weights, digest = self.publish_weights(ctx, staged_weights)
        witness = TrainWitness(
            ctx.run_id, ctx.candidate_sha256, train.loaded_files, weights.relative_to(base).as_posix(),
            digest, train.updates, 0.0, train.train_tokens, train.samples_attempted, train.observations,
        )
        _write_staged(witness_path, to_dict(witness))

    def execute(self, scenario, ctx):
        base = self.runs / ctx.run_id
        stage = ctx.stage
        with TemporaryDirectory(dir=base, prefix=".stage-") as scratch:
            work = Path(scratch)
            if stage.operation == PAIRED:
                progress = PairProgress(ctx, base, work)
                if progress.pending:
                    self._sandbox(scenario, ctx, work, progress)
                    progress.require_complete()
                return stage.outputs
            if stage.operation == "gc":
                weights, receipt = ctx.inputs["weights"], ctx.outputs["gc"]
                existed = weights.exists()
                self.collect(ctx, weights)
                if not existed and receipt.is_file():
                    return stage.outputs
                _write_staged(work / receipt.relative_to(base),
                              {"schema_version": SCHEMA_VERSION, "run_id": ctx.run_id, "deleted": existed})
            else:
                reply = self._sandbox(scenario, ctx, work)
                if stage.operation == "train":
                    self._train(ctx, reply, work, base)
            for key, path in ctx.outputs.items():
                if stage.operation == "train" and key == "weights":
                    continue
                staged = work / path.relative_to(base)
                if (not staged.exists() or staged.is_symlink() or not staged.resolve().is_relative_to(work)
                        or any(item.is_symlink() for item in staged.rglob("*"))):
                    raise RunError(ErrorCode.EVIDENCE_FAILED, stage.name, f"Missing or unsafe output role {key}")
                path.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(path)
        return stage.outputs


def run_stage(state: Path, run_id: str, stage_name: str):
    record = json.loads((state / "runs" / run_id / "request.json").read_bytes())
    stage, = (from_dict(Stage, row) for row in record["stages"] if row["name"] == stage_name)
    request = from_dict(Submission, {"schema_version": SCHEMA_VERSION,
                                    **{field: record[field] for field in _SUBMISSION_FIELDS}})
    options = dict(record["site"]["runtime"])
    name = options.pop("name")
    factory = RUNTIMES.get(name) or _installed("robust_rsi.runtimes", name)
    runtime = factory({**options, "state": str(state)})
    context = runtime.prepare(run_id, request, stage)
    outputs = runtime.execute(request.scenario, context)
    evidence = {"outputs": outputs}
    if stage.operation in {"infer", PAIRED}:
        witness = from_dict(TrainWitness, json.loads(context.inputs["witness"].read_bytes()))
        evidence["reloaded_weights_sha256"] = witness.weights_sha256
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--stage")
    parser.add_argument("--guest")
    args = parser.parse_args()
    boundary = args.stage or "worker"
    try:
        with redirect_stdout(sys.stderr):
            if args.guest:
                ctx = from_dict(Context, json.loads((_GUEST_RUN / ".context.json").read_bytes()))
                boundary = ctx.stage.name
                value = _dispatch(args.guest, ctx)
            else:
                value = run_stage(args.state, args.run_id, args.stage)
    except RunError as exc:
        value = {"error": to_dict(Error(exc.code, exc.stage, exc.message))}
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        value = {"error": to_dict(Error(ErrorCode.EXECUTION_FAILED, boundary, str(exc)))}
    reply = {"schema_version": SCHEMA_VERSION, **value}
    if args.guest:
        _write_staged(_GUEST_RUN / ".reply.json", reply)
    else:
        print(json.dumps(reply, allow_nan=False))
    return int("error" in value)


if __name__ == "__main__":
    raise SystemExit(main())
