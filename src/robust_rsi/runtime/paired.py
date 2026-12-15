"""Run paired inference in one trusted guest, committing each completed panel."""

from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.inference import (
    PANELS, checkpoint_path, checkpoint_record, panel_roles, read_checkpoint, regular_file,
)
from robust_rsi.contracts.io import atomic, file_hash, read
from .weights import verify_reload

_START = ".inference-start.json"


def _for_panel(ctx, panel):
    inputs = {k: v for k, v in ctx.inputs.items() if "--" not in k}
    inputs.update(panel_roles(ctx.inputs, panel))
    sources = {k: v for k, v in ctx.stage.inputs.items() if "--" not in k}
    sources.update(panel_roles(ctx.stage.inputs, panel))
    stage = replace(ctx.stage, operation="infer", panel=panel, inputs=sources,
                    outputs=panel_roles(ctx.stage.outputs, panel))
    return replace(ctx, stage=stage, inputs=inputs, outputs=panel_roles(ctx.outputs, panel))


def infer_in_guest(plugin, ctx, root, item_keys):
    start = read(root / _START)
    panels = start["panels"]
    if (not getattr(plugin, "shared_inference", False)
            or not panels or panels != [p for p in PANELS if p in panels]):
        raise RunError(ErrorCode.INVALID_INPUT, ctx.stage.name, "Invalid shared inference request")
    witness = read(ctx.inputs["witness"])
    verify_reload(ctx.inputs["weights"], witness["weights_sha256"])
    first = _for_panel(ctx, panels[0])
    loaded = plugin.load_for_infer(first, ctx.inputs["weights"])
    try:
        for panel in panels:
            view = _for_panel(ctx, panel)
            plugin.infer_panel(view, panel, loaded, view.outputs["predictions"])
            for artifact in view.outputs.values():
                item_keys(artifact, "text", ctx.stage.name)
            record = checkpoint_record(root, ctx.stage, panel, witness, ctx.run_id,
                                       ctx.candidate_sha256, start["engine_id"])
            atomic(checkpoint_path(root, ctx.stage, panel), record)
    finally:
        plugin.close_inference(loaded)
    return {"reloaded_weights_sha256": witness["weights_sha256"]}


def _publish_file(work, root, artifact):
    source = regular_file(work, artifact["path"])
    destination = root / artifact["path"]
    if destination.parent.resolve() != destination.parent:
        raise ValueError("Inference destination escapes the run directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with source.open("rb") as data:
                shutil.copyfileobj(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
            if file_hash(temporary) != artifact["sha256"]:
                raise ValueError("Inference artifact changed during publication")
            temporary.replace(destination)
            directory = os.open(destination.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


class PairProgress:
    """Promote only complete panel outputs into the registered private run."""

    def __init__(self, ctx, run, work):
        self.ctx, self.run, self.work = ctx, run, work
        self.witness = read(ctx.inputs["witness"])
        self.pending = [
            panel for panel in PANELS if self._checkpoint(run, panel) is None
        ]
        self.engine_id = uuid4().hex
        if self.pending:
            atomic(work / _START, {"panels": self.pending, "engine_id": self.engine_id})

    def _checkpoint(self, root, panel):
        ctx = self.ctx
        return read_checkpoint(root, ctx.stage, panel, ctx.run_id, ctx.candidate_sha256, witness=self.witness)

    def _publish_ready(self):
        for panel in self.pending[:]:
            record = self._checkpoint(self.work, panel)
            if record is None:
                continue
            if record["engine_id"] != self.engine_id:
                raise RunError(ErrorCode.EVIDENCE_FAILED, self.ctx.stage.name, "Unexpected inference engine identity")
            try:
                for artifact in record["artifacts"].values():
                    _publish_file(self.work, self.run, artifact)
                atomic(checkpoint_path(self.run, self.ctx.stage, panel), record)
            except (OSError, ValueError) as exc:
                raise RunError(ErrorCode.EVIDENCE_FAILED, self.ctx.stage.name, f"Could not publish {panel} outputs") from exc
            self.pending.remove(panel)

    def run_guest(self, argv):
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=sys.stderr) as process:
            try:
                while True:
                    self._publish_ready()
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
                    self._publish_ready()
                    return process
            finally:
                if process.poll() is None:
                    process.kill()

    def require_complete(self):
        if self.pending:
            raise RunError(ErrorCode.EVIDENCE_FAILED, self.ctx.stage.name, "Incomplete paired inference outputs")
