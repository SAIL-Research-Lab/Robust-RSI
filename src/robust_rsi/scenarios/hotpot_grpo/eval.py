"""Generate from the reloaded policy and score predictions in a separate CPU role."""

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import json
import os
import sys

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.io import atomic, loads, read
from robust_rsi.contracts.models import Evaluation, SCHEMA_VERSION

from . import compiler_cache
from .episodes import batch_failure, close_panel
from .inputs import questions, retrieval, tools_for


MAX_TURNS = 8
MODEL_RETRIES = 0


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            for row in rows:
                stream.write(json.dumps({"schema_version": SCHEMA_VERSION, **row}, allow_nan=False) + "\n")
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _expected(ctx):
    return 120 if "hotpot_calibration_questions" in ctx.stage.inputs.values() or (
        "hotpot_calibration_answers" in ctx.stage.inputs.values()) else 300


@dataclass
class LoadedPolicy:
    configuration: object
    policy: object
    stack: ExitStack
    panel_assets: tuple | None = None
    kernel_cache: tuple | None = None


def _panel_assets(ctx):
    rows = read(ctx.inputs["questions"])
    if (not isinstance(rows, list) or len(rows) != _expected(ctx)
            or any(not isinstance(row, dict) or set(row) != {"id", "question"}
                   or not isinstance(row["id"], str) or not row["id"]
                   or not isinstance(row["question"], str) for row in rows)
            or len({row["id"] for row in rows}) != len(rows)):
        raise RunError(ErrorCode.INVALID_INPUT, ctx.stage.name, "HotpotQA requires its answer-free frozen panel")
    try:
        collection, binding = retrieval(ctx.inputs["documents"], ctx.inputs["retrieval_index"],
                                        "development" if ctx.stage.panel == "dev" else "heldout")
    except (OSError, ValueError, KeyError) as error:
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "HotpotQA retrieval binding is invalid") from error
    return rows, collection, binding


def _sampling(configuration):
    from surogate.grpo.orchestrator.eval_utils import get_eval_sampling_args

    return get_eval_sampling_args(configuration.eval.sampling) | {"seed": 0}


def load_for_infer(ctx, weights):
    from .checkpoint import adapter_directory
    from .native_config import TrainingSettings, configs

    try:
        from .native_colocate import open_policy

        with ExitStack() as stack:
            parent = ctx.outputs["predictions"].parent
            parent.mkdir(parents=True, exist_ok=True)
            directory = Path(stack.enter_context(TemporaryDirectory(prefix="hotpot-infer-", dir=parent)))
            assets = _panel_assets(ctx)
            configuration = configs(ctx.inputs["base_model"], directory, ctx.seed, TrainingSettings(), training=False)
            witness = read(ctx.inputs["witness"])
            adapter = adapter_directory(weights)
            cache = None
            source, _ = compiler_cache.source_variables(ctx.stage.panel)
            if os.getenv(source) or "compiler_cache" in ctx.outputs:
                cache = stack.enter_context(compiler_cache.use_cache(ctx, lambda: compiler_cache.binding(
                    ctx, witness, assets[0], assets[2], directory,
                    {"sampling": _sampling(configuration[2]), "model_retries": MODEL_RETRIES}, MAX_TURNS,
                )))
            _, policy = stack.enter_context(open_policy(*configuration, adapter=adapter, start_step=witness["updates"]))
            return LoadedPolicy(configuration[2], policy, stack.pop_all(), assets, cache)
    except ImportError as error:
        raise RunError(ErrorCode.UNAVAILABLE, ctx.stage.name, "HotpotQA requires the pinned native engine") from error


async def _generate(ctx, loaded):
    import verifiers as vf
    from surogate.grpo.orchestrator.eval_utils import eval_semaphore
    from surogate.grpo.orchestrator.utils import set_semaphore
    from surogate.grpo.orchestrator.vf_utils import generate
    from surogate.grpo.tool_client import install_tool_token_client
    from surogate.grpo.utils.client import setup_inference_pool

    rows, col, binding = loaded.panel_assets or _panel_assets(ctx)
    ds = questions(rows, generation_only=True)
    env = vf.ToolEnv(tools=tools_for(col), max_turns=MAX_TURNS, dataset=ds, eval_dataset=ds, score_rollouts=False)
    examples = env._get_eval_inputs(-1, 1)
    by_item = {row["info"]["hotpot_id"]: row for row in examples}
    if len(examples) != len(rows) or by_item.keys() != {row["id"] for row in rows}:
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "HotpotQA evaluator changed the frozen panel")
    sources = {by_item[row["id"]]["example_id"]: by_item[row["id"]] for row in rows}
    if len(sources) != len(rows):
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "HotpotQA evaluator reused a native example ID")
    configuration = loaded.configuration
    install_tool_token_client()
    await set_semaphore(configuration.max_concurrent or -1)
    model = configuration.model.name
    pool = None
    attempt = 0

    async def get_client():
        client = await pool.get_next_client()
        return client.model_copy(update={"max_retries": MODEL_RETRIES})

    try:
        pool = await setup_inference_pool(configuration.client, model_name=model, client_type="openai_chat_completions")
        pool.update_model_name(loaded.policy.name)
        await pool.wait_for_ready(model)
        attempt = 1
        results = await generate(env=env, model_name=loaded.policy.name, examples=list(sources.values()),
                                 rollouts_per_example=1, sampling_args=_sampling(configuration),
                                 get_client=get_client, max_retries=0,
                                 semaphore=eval_semaphore(configuration.eval))
    except Exception as error:
        batch_failure(ctx, sources, error, attempt=attempt)
        raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, "HotpotQA inference service failed") from error
    else:
        predictions, episodes = close_panel(ctx, sources, results)
        return predictions, binding | {"episodes": episodes}
    finally:
        if pool is not None:
            failure = sys.exception()
            try:
                await pool.stop()
            except Exception as error:
                if failure is None:
                    raise
                failure.add_note(f"HotpotQA inference pool shutdown failed: {error!r}")


def infer(ctx, panel, loaded, predictions):
    with loaded.stack:
        rows, binding = asyncio.run(_generate(ctx, loaded))
        if loaded.kernel_cache is not None:
            root, cached = loaded.kernel_cache
            if "compiler_cache" in ctx.outputs:
                compiler_cache.export_cache(root, cached, ctx.outputs["compiler_cache"])
            binding["compiler_cache"] = cached
        write_rows(predictions, rows)
        atomic(ctx.outputs["retrieval"], binding)


def score(ctx, panel, predictions, items):
    from .judge import f1

    answers = read(ctx.inputs["answers"])
    expected = _expected(ctx)
    rows = [loads(line) for line in predictions.read_text().splitlines()]
    if (len(rows) != expected or len(answers) != expected or {row["item_id"] for row in rows} != set(answers)
            or any(row["schema_version"] != SCHEMA_VERSION or row["repeat"] != 0
                   or not isinstance(row["text"], str) for row in rows)):
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "HotpotQA predictions differ from the frozen answer keys")
    scored = [{"item_id": row["item_id"], "repeat": 0,
               "value": f1([{"role": "assistant", "content": row["text"]}], answers[row["item_id"]])
               if row["text"].strip() else 0.0}
              for row in rows]
    write_rows(items, scored)
    return Evaluation(ctx.run_id, panel, read(ctx.inputs["witness"])["weights_sha256"],
                      ctx.stage.inputs["predictions"], ctx.stage.outputs["items"],
                      "answer_f1", expected, fsum(row["value"] for row in scored) / expected,
                      "public" if panel == "dev" else "sealed")
