"""R4 stage declarations and native HotpotQA training."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.io import atomic, file_hash, loads, read
from robust_rsi.contracts.models import Stage, TrainOutput

from . import eval as evaluation
from .budget import GROUPS, TrainingBudget
from .candidate import CandidateHookError, HookLaunchError, HookSourceError, launch_workspace
from .candidate_worker import EDITABLE
from .inputs import TRAINING_ITEMS
from .native_config import TrainingSettings
from .probes import probe


GIB = 1024**3
SEEDS = (42, 43, 44)
LINEAGE = "sealed/probe_evidence/hotpot-training.json"
WITNESS = "train_witness.json"
PANELS = {"v0": ("dev", "heldout"), "agent_round": ("dev", "heldout"),
          "agent_final": ("heldout",), "screen": ("score",), "calibrate": ("score",)}
TRAIN_STAGE = {"screen": "train", "calibrate": "train", "v0": "train",
               "agent_round": "train-explore", "agent_final": "train-explore"}


def _panel_stages(panel, calibration, after):
    source = "dev" if panel == "dev" else "heldout"
    split = "calibration" if calibration else source
    prefix = "sealed/" if panel == "heldout" else ""
    predictions = f"{prefix}{panel}_predictions.jsonl"
    infer = Stage(f"{panel}-infer", "infer", (after,), {
        "base_model": "hotpot_base_model", "questions": f"hotpot_{split}_questions",
        "documents": "hotpot_train_docs" if source == "dev" else "hotpot_heldout_docs",
        "retrieval_index": "hotpot_development_index" if source == "dev" else "hotpot_heldout_index",
        "weights": "weights", "witness": WITNESS,
    }, {"predictions": predictions, "retrieval": f"sealed/probe_evidence/{panel}-retrieval.json"},
        gpu=1, cpu=8, ram_bytes=32 * GIB, wall_seconds=1800, panel=panel)
    score = Stage(f"{panel}-score", "score", (infer.name,), {
        "predictions": predictions, "answers": f"hotpot_{split}_answers", "witness": WITNESS,
    }, {"items": f"{prefix}{panel}_items.jsonl", "evaluation": f"{prefix}{panel}_eval.json"},
        cpu=2, ram_bytes=2 * GIB, wall_seconds=300, panel=panel)
    return infer, score


def _training_settings(stage, source):
    if stage.operation != "train" or stage.name not in TRAIN_STAGE.values():
        raise RunError(ErrorCode.INVALID_INPUT, stage.name, "Unknown HotpotQA training stage")
    override = source / "training.json"
    if stage.name == "train" or not override.is_file():
        return TrainingSettings(), {}
    payload = override.read_bytes()
    try:
        settings = TrainingSettings.parse(loads(payload))
    except ValueError as error:
        raise CandidateHookError("Invalid HotpotQA training.json") from error
    return settings, {override.name: sha256(payload).hexdigest()}


class HotpotGRPO:
    load_for_infer = staticmethod(evaluation.load_for_infer)
    infer = staticmethod(evaluation.infer)
    score = staticmethod(evaluation.score)
    probe = staticmethod(probe)

    def plan(self, request):
        if request.seed not in SEEDS:
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "HotpotQA uses frozen seeds 42, 43 and 44")
        if request.run_mode not in PANELS or request.eval_slice not in {"full", "calibration_slice"}:
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "Unknown HotpotQA mode or panel")
        calibration = request.eval_slice == "calibration_slice"
        if calibration and request.run_mode not in {"screen", "calibrate"}:
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "Research rounds use the complete HotpotQA panels")
        if request.run_mode == "screen" and request.seed != 42:
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "HotpotQA first screening uses seed 42")

        train = TRAIN_STAGE[request.run_mode]
        stages = [Stage(train, "train", inputs={
            "source": "workspace", "base_model": "hotpot_base_model",
            "rows": "hotpot_train_rows", "documents": "hotpot_train_docs", "retrieval_index": "hotpot_development_index",
        }, outputs={"weights": "weights", "witness": WITNESS, "training_log": "train_log.jsonl", "lineage": LINEAGE},
            gpu=1, cpu=12, ram_bytes=64 * GIB, wall_seconds=3599)]
        tails = []
        previous_gpu = train
        for panel in PANELS[request.run_mode]:
            infer, score = _panel_stages(panel, calibration, previous_gpu)
            stages.extend((infer, score))
            previous_gpu = infer.name
            tails.append(score.name)
        stages.append(Stage("probe", "probe", (train,), {
            "lineage": LINEAGE, "witness": WITNESS, "probe_catalog": "hotpot_probe_catalog",
        }, {"probes": "sealed/probes.json", "evidence": "sealed/probe_evidence/hotpot.json"},
            gpu=0, cpu=2, ram_bytes=2 * GIB, wall_seconds=300))
        stages.append(Stage("gc", "gc", (*tails, "probe"), {"weights": "weights"}, {"gc": "gc.json"}))
        return stages

    def train(self, ctx):
        from .native_config import configs, learning_rates
        from .native_env import training_environment
        from .runtime import NativeRuntime

        submitted = ctx.inputs["source"]
        if any(not (submitted / name).is_file() for name in EDITABLE):
            raise RunError(ErrorCode.INVALID_INPUT, ctx.stage.name, "HotpotQA workspace is missing required files")
        expected = {name: file_hash(submitted / name) for name in EDITABLE}
        parent = ctx.outputs["weights"].parent
        parent.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix=".hotpot-lora-", dir=parent))
        try:
            settings, config_files = _training_settings(ctx.stage, submitted)
            with (TemporaryDirectory(prefix="hotpot-train-", dir=parent) as temporary,
                  launch_workspace(submitted, expected) as workspace):
                directory = Path(temporary)
                loaded = workspace.loaded()
                from .native_colocate import train_native

                native = configs(ctx.inputs["base_model"], directory, ctx.seed, settings, training=True)
                budget = TrainingBudget(learning_rates(native[0], settings.updates), GROUPS, settings.rollouts_per_example)
                runtime = NativeRuntime(directory, ctx.seed, workspace, budget)
                recipe = {"mode": "exploration" if ctx.stage.name == "train-explore" else "frozen",
                          "schedule_steps": native[0].max_steps, "training_items": TRAINING_ITEMS,
                          "groups_per_update": GROUPS, **asdict(settings)}
                source_files = loaded | config_files
                try:
                    with training_environment(ctx, directory, workspace):
                        train_native(native, runtime, staging)
                finally:
                    atomic(ctx.outputs["lineage"], runtime.lineage() | {
                        "candidate_sha256": ctx.candidate_sha256, "source_files": source_files, "recipe": recipe,
                        "sampling": budget.sampling(), "optimizer_updates": budget.updates,
                    })
                reward_sources = [read(path) for path in directory.glob("reward-source-*.json")]
                if not reward_sources or any(files != loaded for files in reward_sources):
                    raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "HotpotQA reward process loaded different files")
                bindings = {read(path)["ordered_docs_sha256"] for path in directory.glob("index-*.json")}
                if len(bindings) != 1:
                    raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "HotpotQA training retrieval binding is inconsistent")
                retrieval = bindings.pop()
                ctx.outputs["training_log"].parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(directory / "train-log.jsonl", ctx.outputs["training_log"])
                return TrainOutput(staging, sorted(source_files), len(budget.updates),
                                   train_tokens=sum(row["tokens"] for row in budget.updates),
                                   samples_attempted=len(budget.issued),
                                   observations={"source_files": source_files, "recipe": recipe,
                                                 "retrieval_sha256": retrieval, "sampling": budget.sampling()})
        except BaseException as error:
            shutil.rmtree(staging, ignore_errors=True)
            if isinstance(error, CandidateHookError):
                raise RunError(ErrorCode.CANDIDATE_FAILED, ctx.stage.name, str(error)) from error
            if isinstance(error, HookSourceError):
                raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, str(error)) from error
            if isinstance(error, HookLaunchError):
                raise RunError(ErrorCode.UNAVAILABLE, ctx.stage.name, str(error)) from error
            if isinstance(error, ImportError):
                raise RunError(ErrorCode.UNAVAILABLE, ctx.stage.name, "HotpotQA requires the pinned native engine") from error
            if isinstance(error, Exception) and not isinstance(error, RunError):
                raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, str(error)) from error
            raise
