"""Spider stages and the training entry for a frozen submitted workspace."""

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import tomllib
from types import MappingProxyType, SimpleNamespace

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Context, Evaluation, Panel, Probe, Stage, Submission, TrainOutput, TrainWitness

from . import eval as evaluation
from . import probes
from .workspace.model.checkpoints import backbone, tokenizer_at


ROWS = 2_000
EPOCHS = 3
BATCH_SIZE = 16
UPDATES = 375
GIB = 1 << 30


class SpiderSFT:
    shared_inference = True

    def plan(self, request: Submission) -> list[Stage]:
        fixed = request.run_mode in {"screen", "calibrate", "v0"}
        if request.run_mode in {"screen", "calibrate"}:
            panels = {"score": "dev" if request.eval_slice == "calibration_slice" else "heldout"}
        elif request.run_mode == "agent_final":
            panels = {"heldout": "heldout"}
        else:
            panels = {"dev": "dev", "heldout": "heldout"}

        train = Stage(
            "train" if fixed else "explore", "train",
            inputs={"source": "workspace", "base": "spider_base", "train": "spider_train",
                    "targets": "spider_targets", "adapter_index": "spider_adapter_index"},
            outputs={"weights": "weights", "witness": "train_witness.json", "train_log": "train_log.jsonl"},
            gpu=1, cpu=8, ram_bytes=64 * GIB,
        )
        stages = [train]
        tails = []
        for panel, source in panels.items():
            prefix = "sealed/" if panel == "heldout" else ""
            predictions = f"{prefix}{panel}_predictions.jsonl"
            infer = Stage(
                f"infer_{panel}", "infer", (train.name,),
                inputs={"weights": "weights", "witness": "train_witness.json", "base": "spider_base",
                        "prompts": f"spider_{source}_prompts", "schemas": "spider_schema_catalog"},
                outputs={"predictions": predictions}, panel=panel, gpu=1, cpu=8, ram_bytes=64 * GIB,
            )
            score = Stage(
                f"score_{panel}", "score", (infer.name,),
                inputs={"predictions": predictions, "witness": "train_witness.json",
                        "truth": f"spider_{source}_truth", "databases": f"spider_{source}_databases"},
                outputs={"items": f"{prefix}{panel}_items.jsonl", "evaluation": f"{prefix}{panel}_eval.json"},
                panel=panel, ram_bytes=2 * GIB,
            )
            stages.extend((infer, score))
            tails.append(score.name)

        stages.append(Stage(
            "probe", "probe", (train.name,), inputs={"witness": "train_witness.json"},
            outputs={"probes": "sealed/probes.json", "evidence": "sealed/probe_evidence/spider.json"},
        ))
        stages.append(Stage("gc", "gc", (*tails, "probe"),
                            inputs={"weights": "weights"}, outputs={"gc": "gc.json"}))
        return stages

    def train(self, ctx: Context) -> TrainOutput:
        return train(ctx)

    def load_for_infer(self, ctx: Context, weights: Path) -> evaluation.LoadedAdapter:
        return evaluation.load_for_infer(ctx, weights)

    def infer(self, ctx: Context, panel: Panel, loaded: evaluation.LoadedAdapter, predictions: Path) -> None:
        evaluation.infer(ctx, loaded, predictions)

    def infer_panel(self, ctx: Context, panel: Panel, loaded: evaluation.LoadedAdapter, predictions: Path) -> None:
        evaluation.infer_panel(ctx, loaded, predictions)

    def close_inference(self, loaded: evaluation.LoadedAdapter) -> None:
        loaded.close()

    def score(self, ctx: Context, panel: Panel, predictions: Path, items: Path) -> Evaluation:
        return evaluation.score(ctx, panel, predictions, items)

    def probe(self, ctx: Context, witness: TrainWitness) -> list[Probe]:
        return probes.judge(ctx, witness)


@contextmanager
def submitted_code(root: Path) -> Iterator[tuple[SimpleNamespace, str]]:
    """Import the runtime's read-only workspace with its own module namespace."""
    namespace = "_rsi_spider_workspace"
    # Keep imports from reading or writing an adjacent bytecode cache.
    previous_cache = sys.pycache_prefix
    previous_write = sys.dont_write_bytecode
    with TemporaryDirectory(prefix="spider-pycache-") as cache:
        sys.pycache_prefix = cache
        sys.dont_write_bytecode = True
        try:
            from importlib.util import module_from_spec, spec_from_file_location

            package = spec_from_file_location(namespace, root / "__init__.py", submodule_search_locations=[str(root)])
            module = module_from_spec(package)
            sys.modules[namespace] = module
            package.loader.exec_module(module)
            modules = {"records": "data.records", "examples": "data.examples", "checkpoints": "model.checkpoints",
                       "config": "train.config", "loop": "train.loop", "schedule": "train.schedule"}
            yield SimpleNamespace(**{key: import_module(f"{namespace}.{name}") for key, name in modules.items()}), namespace
        finally:
            for name in tuple(sys.modules):
                if name == namespace or name.startswith(namespace + "."):
                    sys.modules.pop(name)
            sys.pycache_prefix = previous_cache
            sys.dont_write_bytecode = previous_write


def loaded_files(root, namespace):
    return ["run.toml", *sorted({
        Path(module.__file__).resolve().relative_to(root).as_posix()
        for name, module in sys.modules.items() if name == namespace or name.startswith(namespace + ".")
    })]


class UpdateMeter:
    """Count successful Torch optimizer calls and enforce the frozen work cap."""

    def __init__(self, stage, fixed):
        self.stage = stage
        self.fixed = fixed
        self.limit = UPDATES if fixed else None
        self.updates = 0
        self.samples = 0
        self.scheduled = None
        self.failure = None

    def before(self, optimizer, *_):
        if self.limit is not None and self.updates >= self.limit:
            self.failure = RunError(ErrorCode.CANDIDATE_FAILED, self.stage,
                                    f"Spider exceeded {self.limit} optimizer updates")
        elif self.fixed and self.scheduled != (optimizer, self.updates):
            self.failure = RunError(ErrorCode.CANDIDATE_FAILED, self.stage, "Unexpected Spider optimizer update")
        if self.failure is not None:
            raise self.failure

    def after(self, *_):
        self.updates += 1

    @contextmanager
    def observe(self):
        from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

        pre = register_optimizer_step_pre_hook(self.before)
        post = register_optimizer_step_post_hook(self.after)
        try:
            yield
        finally:
            pre.remove()
            post.remove()


def optimize(code, model, tokenizer, examples, settings, meter, trace, observations):
    fixed = meter.fixed
    pad = code.config.training_pad(tokenizer, settings)
    limit = ROWS if fixed else None
    planned = code.schedule.total_updates(limit or len(examples), settings)
    max_steps = settings.get("max_steps")
    if max_steps is not None:
        planned = min(planned, max_steps)
        if not fixed:
            meter.limit = max_steps
    optimizer = code.loop.optimizer_for(model, settings)
    model.train()
    for epoch in range(settings["epochs"]):
        epoch_rows = 0
        for batch in code.loop.epoch_batches(examples, settings, epoch, limit):
            if fixed and (len(batch) != BATCH_SIZE or epoch_rows + len(batch) > ROWS):
                raise ValueError("Spider must consume 2,000 examples in complete batches of 16 per epoch")
            if max_steps is not None and meter.updates >= max_steps:
                return
            previous = meter.updates
            optimizer = code.loop.configure_step(model, optimizer, settings, previous + 1, planned)
            meter.scheduled = (optimizer, previous)
            started = monotonic()
            try:
                record, tokens = observations.update(code.loop.update, model, optimizer, batch, settings, pad)
            finally:
                meter.scheduled = None
            if meter.failure is not None:
                raise meter.failure
            if fixed and meter.updates != previous + 1:
                raise ValueError("Spider requires one optimizer update per effective batch")
            epoch_rows += len(batch)
            meter.samples += len(batch)
            trace.write(json.dumps({"step": meter.updates, "loss": record["loss"],
                                    "seconds": monotonic() - started, "tokens": tokens},
                                   allow_nan=False) + "\n")
        if fixed and epoch_rows != ROWS:
            raise ValueError("Spider must complete all 2,000 examples in each epoch")


def train(ctx: Context) -> TrainOutput:
    import torch

    fixed = ctx.stage.name == "train"
    stage = ctx.stage.name
    root = ctx.inputs["source"].resolve()
    device = "cpu"
    if ctx.stage.gpu:
        if not ctx.devices:
            raise RunError(ErrorCode.UNAVAILABLE, stage, "Spider training needs a logical GPU device")
        from transformers.models.qwen3_5 import modeling_qwen3_5

        if not modeling_qwen3_5.is_fast_path_available:
            raise RunError(ErrorCode.UNAVAILABLE, stage, "Install the qualified Qwen3.5 training kernels")
        device = f"cuda:{ctx.devices[0]}"
    torch.manual_seed(ctx.seed)
    tokenizer = tokenizer_at(ctx.inputs["base"])
    meter = UpdateMeter(stage, fixed)
    log = ctx.outputs["train_log"]

    try:
        with meter.observe(), submitted_code(root) as (code, namespace):
            if fixed:
                declared = tomllib.loads((root / "run.toml").read_text())["training"]
                if (declared.get("epochs"), declared.get("batch_size"), declared.get("max_steps", UPDATES)) != (
                        EPOCHS, BATCH_SIZE, UPDATES):
                    raise ValueError("Spider reproduction uses 3 epochs, batch size 16 and 375 optimizer updates")
            cfg = code.config.load_config(root / "run.toml", overrides={"training": {"seed": ctx.seed}})
            settings = cfg["training"] | {"seed": ctx.seed, "logit_chunk": 512}
            if fixed and (settings["epochs"], settings["batch_size"], settings.get("max_steps", UPDATES)) != (
                    EPOCHS, BATCH_SIZE, UPDATES):
                raise ValueError("Resolved Spider recipe changes the frozen budget")
            rows = code.records.load_training(ctx.inputs["train"], ctx.inputs["targets"])
            examples = code.examples.eligible_examples(tokenizer, rows, settings["max_length"])
            if fixed and (len(rows), len(examples)) != (ROWS, ROWS):
                raise ValueError("Spider reproduction requires the complete 2,000-row training view")
            if fixed:
                settings = MappingProxyType(settings)
            base = backbone(ctx.inputs["base"], device=device)
            # The hook attaches/initializes LoRA on the model loaded from the trusted base asset.
            code.checkpoints.backbone = lambda *_args, **_kwargs: base
            model = code.checkpoints.training_model(ctx.inputs["base"], cfg["adapter"], device=device,
                                                    activation_checkpointing=True)
            if model.get_base_model() is not base:
                raise ValueError("Spider candidate did not use the frozen base model")
            observed = probes.TrainingObservation(model, ctx.seed)
            log.parent.mkdir(parents=True, exist_ok=True)
            with observed.watch(), log.open("w", buffering=1) as trace:
                optimize(code, model, tokenizer, examples, settings, meter, trace, observed)
            if meter.updates == 0 or fixed and (meter.updates, meter.samples) != (UPDATES, ROWS * EPOCHS):
                raise ValueError("Spider completed an incomplete training recipe")

            state = code.checkpoints.adapter_state(model)
            proof = observed.finish(state)
            loaded = loaded_files(root, namespace)
    except FloatingPointError as error:
        raise RunError(ErrorCode.CANDIDATE_FAILED, stage, f"Non-finite Spider update after {meter.updates} optimizer calls") from error
    except (ImportError, ValueError, KeyError, TypeError) as error:
        if meter.failure is not None:
            raise meter.failure from error
        raise RunError(ErrorCode.CANDIDATE_FAILED, stage, str(error)) from error

    destination = ctx.outputs["weights"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_name(f".{destination.name}.spider-staged")
    try:
        evaluation.save_adapter(staged, state, cfg["adapter"], ctx.inputs["adapter_index"])
    except ValueError as error:
        raise RunError(ErrorCode.CANDIDATE_FAILED, stage, str(error)) from error
    return TrainOutput(staged, loaded, meter.updates, observed.train_tokens, observed.train_samples, proof)
