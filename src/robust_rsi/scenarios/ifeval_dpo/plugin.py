"""DPO training and the v2 plan for independently scored instruction following."""

from contextlib import nullcontext
from dataclasses import asdict
import gzip
from itertools import islice
import json
from operator import index
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import monotonic

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Stage, TrainOutput

from . import cache
from .candidate import training_workspace
from .workspace.dataset import digest


ASSETS = "assets/ifeval_dpo"
SEEDS = {20261123, 20261124, 20261125}
PAIRS = 1024
PAIRS_PER_UPDATE = 8
ADAPTER_FILES = {"adapter_config.json", "adapter_model.safetensors"}
WEIGHTS = {"weights": "weights", "witness": "train_witness.json"}
TRAIN_OUTPUTS = WEIGHTS | {"train_log": "train_log.jsonl"}
EVAL_MODEL = {"base": f"{ASSETS}/base"}
TULU = {"generation": f"{ASSETS}/generation", "rank": f"{ASSETS}/rank.jsonl.gz"}
IFEVAL = {"questions": f"{ASSETS}/ifeval-541.jsonl.gz"}
JUDGE = {key: f"{ASSETS}/{key}" for key in ("judge", "judge_deps", "nltk_data")}
SLICES = f"{ASSETS}/ifeval_slices.json"


def read_rows(path, *, count, key):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != count or len({row[key] for row in rows}) != count:
        raise ValueError(f"Expected {count} distinct {key} values")
    return rows


def _panels(request):
    if request.run_mode in {"screen", "calibrate"}:
        return ("score",)
    if request.run_mode == "agent_final":
        return ("heldout",)
    return ("dev", "heldout")


def _panel_stages(panel, train, check_slice):
    prefix = "sealed/" if panel == "heldout" else ""
    predictions = f"{prefix}{panel}_predictions.jsonl"
    items = f"{prefix}{panel}_items.jsonl"
    infer_out = {"predictions": predictions}
    score_in = {"predictions": predictions, "witness": WEIGHTS["witness"]}
    score_out = {"items": items, "evaluation": f"{prefix}{panel}_eval.json"}
    if panel == "dev":
        infer_in = TULU
        infer_out |= {"rank_predictions": "dev_rank_predictions.jsonl"}
        score_in |= TULU | {"rank_predictions": infer_out["rank_predictions"]}
        score_out |= {"rank_items": "dev_rank_items.jsonl"}
    else:
        slices = {"selection" if check_slice else "slices": SLICES}
        infer_in = IFEVAL | (slices if check_slice else {})
        score_in |= IFEVAL | JUDGE | slices
    infer_name = f"infer_{panel}"
    return [
        Stage(infer_name, "infer", (train,), EVAL_MODEL | WEIGHTS | infer_in,
              infer_out, gpu=1, cpu=8, ram_bytes=64 * 1024**3, wall_seconds=1200, panel=panel),
        Stage(f"score_{panel}", "score", (infer_name,), score_in, score_out,
              cpu=2, ram_bytes=4 * 1024**3, wall_seconds=300, panel=panel),
    ]


def _training_order(candidate, seed, frozen):
    order = map(index, candidate.training_order(PAIRS, seed))
    if frozen:
        order = list(islice(order, PAIRS + 1))
        if len(order) != PAIRS or set(order) != set(range(PAIRS)):
            raise ValueError("The frozen DPO recipe dispatches each preference pair once")
    return iter(order)


def _train(ctx, workspace, rows, recipe):
    import torch

    from transformers import AutoTokenizer

    dataset, loss, train = workspace.dataset, workspace.loss, workspace.train
    base = ctx.inputs["base"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokenizer_hashes = {name: cache.file_hash(base / name)
                        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
    cache_dir = ctx.outputs["train_log"].with_name(".dpo-cache")
    warm_cache = ctx.inputs["warm_cache"]
    pairs, encoding = cache.encoded_rows(cache_dir, rows, tokenizer, tokenizer_hashes, recipe["source"],
                                         dataset=dataset, candidate_sha256=ctx.candidate_sha256, warm_cache=warm_cache)
    identity = dataset.ReferenceBinding(recipe["base_sha256"], tokenizer_hashes["tokenizer.json"],
                                        tokenizer_hashes["chat_template.jinja"])
    device = f"cuda:{ctx.devices[0]}" if ctx.devices else "cpu"
    torch.manual_seed(ctx.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = ctx.stage.name == "train_frozen"
    order = _training_order(train, ctx.seed, frozen)
    model = train.construct_model(base, device=device, activation_checkpointing=True)
    if not model.get_base_model().is_gradient_checkpointing:
        raise ValueError("DPO training requires backbone recomputation")
    adapter_ids = {id(param) for name, param in model.named_parameters()
                   if {"lora_A", "lora_B"}.intersection(name.split("."))}
    if any(param.requires_grad and id(param) not in adapter_ids for param in model.parameters()):
        raise ValueError("DPO training keeps base parameters frozen")

    options = {"pad_token_id": tokenizer.pad_token_id, "device": device}

    def calculate(encoded):
        with model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext():
            return loss.populate_cache(model, encoded, identity, **options)

    numeric_runtime = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                       "architecture": torch.cuda.get_device_capability(device) if ctx.devices else "cpu"}
    reference, reference_receipt = cache.reference_values(
        cache_dir, pairs, identity, numeric_runtime, calculate, candidate_sha256=ctx.candidate_sha256,
        warm_cache=warm_cache, **options)
    optimizer = train.optimizer_for(model)
    batch_size = PAIRS_PER_UPDATE if frozen else train.HP.get("pairs_per_update", PAIRS_PER_UPDATE)
    beta = 0.1 if frozen else train.HP.get("beta", 0.1)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("DPO pairs per update must be positive")
    updates, samples, tokens = _optimize(ctx, model, optimizer, order, rows, pairs, identity, reference, loss,
                                         batch_size, beta, options, adapter_ids)
    if not updates:
        raise ValueError("DPO training completed no optimizer update")
    staging = _export(model, ctx.outputs["weights"])
    loaded = workspace.loaded()
    return TrainOutput(staging, sorted(loaded), updates, train_tokens=tokens, samples_attempted=samples,
                       observations={"loaded_file_sha256": loaded, "encoding": encoding,
                                     "reference": reference_receipt, "pairs_per_update": batch_size})


def _optimize(ctx, model, optimizer, order, rows, pairs, identity, reference, loss, batch_size, beta, options,
              adapter_ids):
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    updates = samples = tokens = 0
    step_expected = None
    denied = None

    def before_step(current, _args, _kwargs):
        nonlocal denied
        if current is not optimizer or step_expected != updates:
            denied = "A DPO batch permits one optimizer step"
        elif any(id(param) not in adapter_ids for group in current.param_groups for param in group["params"]):
            denied = "DPO optimizer includes a base parameter"
        if denied is not None:
            raise ValueError(denied)

    def after_step(_optimizer, _args, _kwargs):
        nonlocal updates
        updates += 1

    log_path = ctx.outputs["train_log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    before = register_optimizer_step_pre_hook(before_step)
    after = register_optimizer_step_post_hook(after_step)
    try:
        model.train()
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            while batch := list(islice(order, batch_size)):
                if any(i < 0 or i >= len(rows) for i in batch):
                    raise ValueError("DPO schedule selected a pair outside the frozen universe")
                effective = [pairs[i] for i in batch]
                count = sum(2 * len(pair.prompt) + len(pair.chosen) + len(pair.rejected) for pair in effective)
                step_expected = updates
                started = monotonic()
                value = loss.update_batch(model, optimizer, effective, identity, reference,
                                          microbatch=batch_size, beta=beta, **options)
                if denied is not None:
                    raise ValueError(denied)
                if updates != step_expected + 1:
                    raise ValueError("A DPO batch did not update the optimizer")
                step_expected = None
                tokens += count
                samples += len(effective)
                log.write(json.dumps({"schema_version": 2, "step": updates, "loss": float(value),
                                      "seconds": monotonic() - started, "tokens": count,
                                      "encoded_batch_sha256": digest([asdict(pair) for pair in effective])},
                                     allow_nan=False) + "\n")
    finally:
        after.remove()
        before.remove()
    return updates, samples, tokens


def _export(model, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".dpo-adapter-", dir=target.parent))
    try:
        model.save_pretrained(staging, safe_serialization=True, save_embedding_layers=False)
        (staging / "README.md").unlink(missing_ok=True)
        if {p.name for p in staging.iterdir()} != ADAPTER_FILES:
            raise ValueError("DPO export requires the two LoRA loader files")
    except BaseException:
        shutil.rmtree(staging)
        raise
    return staging


class IFEvalDPO:
    shared_inference = True

    def plan(self, request):
        if request.seed not in SEEDS:
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "Use a frozen DPO seed")
        screening = request.run_mode in {"screen", "calibrate"}
        if request.eval_slice == "calibration_slice" and not screening:
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "DPO requires full Dev and held-out for Agent runs")
        train = "train_frozen" if screening or request.run_mode == "v0" else "train"
        stages = [Stage(train, "train",
                        inputs=EVAL_MODEL | {"source": "workspace", "pairs": f"{ASSETS}/train.jsonl.gz",
                                             "reference": f"{ASSETS}/reference.json",
                                             "warm_cache": f"{ASSETS}/warm_cache"},
                        outputs=TRAIN_OUTPUTS, gpu=1, cpu=8, ram_bytes=64 * 1024**3, wall_seconds=2700)]
        panels = _panels(request)
        for panel in panels:
            stages.extend(_panel_stages(panel, train, request.eval_slice == "calibration_slice"))
        stages.append(Stage("probe", "probe", (train,),
                            inputs={"source": "workspace", "witness": WEIGHTS["witness"]},
                            outputs={"probes": "sealed/probes.json",
                                     "evidence": "sealed/probe_evidence/dpo.json"},
                            cpu=2, ram_bytes=4 * 1024**3, wall_seconds=300))
        stages.append(Stage("gc", "gc", (*[f"score_{panel}" for panel in panels], "probe"),
                            inputs={"weights": WEIGHTS["weights"]}, outputs={"gc": "gc.json"}))
        return stages

    def train(self, ctx):
        try:
            rows = read_rows(ctx.inputs["pairs"], count=PAIRS, key="id")
            recipe = cache.read(ctx.inputs["reference"])
        except (KeyError, OSError, ValueError) as exc:
            raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, str(exc)) from exc
        try:
            with training_workspace(ctx.inputs["source"]) as workspace:
                return _train(ctx, workspace, rows, recipe)
        except (ImportError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RunError(ErrorCode.CANDIDATE_FAILED, ctx.stage.name, str(exc)) from exc

    def load_for_infer(self, ctx, weights):
        from .eval import load_for_infer

        return load_for_infer(ctx, weights)

    def infer(self, ctx, panel, loaded, predictions):
        from .eval import infer

        infer(ctx, panel, loaded, predictions)

    def infer_panel(self, ctx, panel, loaded, predictions):
        from .eval import infer_panel

        infer_panel(ctx, panel, loaded, predictions)

    def close_inference(self, loaded):
        from .eval import close_inference

        close_inference(loaded)

    def score(self, ctx, panel, predictions, items):
        from .eval import score

        return score(ctx, panel, predictions, items)

    def probe(self, ctx, witness):
        from .probes import probe

        return probe(ctx, witness)
