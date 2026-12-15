"""Run the frozen OpenEnv episode policy, then score its answers on CPU."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
import socket
import subprocess
import sys
import time

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Evaluation, TrainWitness, from_dict

from .openenv_service import tool_service
from .records import append, read, read_rows, rows_to, write
from .smol_limits import EPISODE_WORKERS, TOOL_SLOTS, NamespaceSlots, resident_limit
from .train import GDN_BACKEND

DRAWS = 8
PANEL_SIZE = {"dev": 61, "heldout": 194, "score": 194}
SLICE_SIZE = 64
MAX_TOOL_OUTPUT = 2000
LAST_TURN = "You have one turn left. Reply with your final answer now."
TOOLS = [
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Run Python code in the live session. Variables persist across calls. pandas and numpy are available.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "The Python code to execute."}}, "required": ["code"]},
    }},
    {"type": "function", "function": {
        "name": "submit_answer",
        "description": "Submit the final answer to the question and end the task. Call it once, when you are sure.",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string", "description": "A single clean value."}}, "required": ["answer"]},
    }},
]


@dataclass
class LoadedStudent:
    model: str
    client: object
    process: subprocess.Popen
    resident_sessions: int
    load_started: float
    model_ready: float | None = None

    def close(self):
        try:
            self.client.close()
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()


def load_for_infer(ctx, weights):
    started = time.perf_counter()
    resident = resident_limit(ctx.stage.name)
    from openai import APIConnectionError, APIStatusError, OpenAI

    if ctx.devices != (0,):
        raise RunError(ErrorCode.UNAVAILABLE, ctx.stage.name, "OPD inference requires one runtime-mapped logical device")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    model = str(weights)
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model, "--port", str(port),
               "--host", "127.0.0.1", "--tokenizer", str(ctx.inputs["student"]), "--max-model-len", "32768",
               "--seed", "0", "--max-num-seqs", "64", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
               "--gdn-prefill-backend", GDN_BACKEND]
    client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="none", max_retries=2)
    try:
        process = subprocess.Popen(command, stdout=sys.stderr, stderr=sys.stderr)
    except BaseException:
        client.close()
        raise
    loaded = LoadedStudent(model, client, process, resident, started)
    try:
        deadline = time.monotonic() + ctx.stage.wall_seconds
        while process.poll() is None and time.monotonic() < deadline:
            try:
                client.with_options(timeout=2, max_retries=0).models.list()
                loaded.model_ready = time.perf_counter()
                return loaded
            except (APIConnectionError, APIStatusError):
                time.sleep(.5)
        raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, "OPD student inference process did not become ready")
    except BaseException:
        loaded.close()
        raise


def _episode(loaded, url, task, slots, max_turns):
    from data_analysis_env import DataAnalysisEnv, extract_answer
    from data_analysis_env.server import sandbox

    answer = None
    messages = [{"role": "user", "content": task["prompt"]}]
    with slots.episode(), DataAnalysisEnv(
        base_url=url, message_timeout_s=300, websocket_ping_interval_s=None,
    ).sync() as env:
        env.reset(split=task["split"], task_id=task["task_id"])
        for turn in range(1, max_turns + 1):
            with slots.timing.measure("model_http_roundtrip"):
                response = loaded.client.chat.completions.create(
                    model=loaded.model, messages=messages, tools=TOOLS, temperature=1.0, max_tokens=2048,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            message = response.choices[0].message
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                return extract_answer(message.content or "")
            for call in message.tool_calls:
                try:
                    arguments = json.loads(call.function.arguments)
                    if call.function.name == "run_python":
                        with slots.tool(), slots.timing.measure("tool_service_roundtrip"):
                            output = str(env.call_tool("run_python", code=str(arguments["code"])))
                        if any(marker in output for marker in (
                            sandbox.START_FAILED_MESSAGE, sandbox.CRASH_MESSAGE, "worker process failed",
                        )):
                            raise RuntimeError("OPD tool sandbox failed")
                    elif call.function.name == "submit_answer":
                        if answer is None:
                            answer = str(arguments["answer"])
                        output = "Answer received."
                    else:
                        output = f"(tool error: unknown tool {call.function.name!r})"
                except (ValueError, TypeError, KeyError) as exc:
                    output = f"(tool error: {type(exc).__name__})"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output[:MAX_TOOL_OUTPUT]})
            if answer is not None:
                return answer
            if turn == max_turns - 1:
                messages[-1]["content"] += f"\n\n{LAST_TURN}"
    return None


def _panel_rows(ctx, role, panel):
    rows = read(ctx.inputs[role])["items"]
    if len(rows) != PANEL_SIZE[panel] or len({row["task_id"] for row in rows}) != len(rows):
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "OPD panel differs from its frozen task count")
    order = [row["task_id"] for row in rows]
    selected = read(ctx.inputs["selection"])["ids"] if "selection" in ctx.inputs else order
    if "selection" in ctx.inputs and (len(selected) != SLICE_SIZE or len(set(selected)) != SLICE_SIZE
                                      or set(selected) - set(order)):
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "OPD calibration differs from the frozen slice")
    return rows, selected


def infer(ctx, panel, loaded, predictions):
    panel_started = time.perf_counter()
    try:
        tasks, selected = _panel_rows(ctx, "tasks", panel)
        chosen = set(selected)
        slots = NamespaceSlots(TOOL_SLOTS, loaded.resident_sessions)
        max_turns = 16 if panel == "dev" else 10
        sandbox = {}
        written = 0

        with tool_service(ctx, predictions, timing=sandbox) as url:
            def predict(entry):
                queued, task, repeat = entry
                slots.timing.add("episode_executor_queue", time.perf_counter() - queued)
                with slots.timing.measure("episode_worker"):
                    for attempt in range(3):
                        try:
                            answer = _episode(loaded, url, task, slots, max_turns)
                            return {"item_id": task["task_id"], "repeat": repeat, "text": answer or ""}
                        except Exception:
                            if attempt == 2:
                                raise
                    raise AssertionError("unreachable")

            # Preserve the frozen full-panel sampling schedule for the calibration slice.
            pairs = ((time.perf_counter(), task, draw) for draw in range(DRAWS) for task in tasks)
            with ThreadPoolExecutor(EPISODE_WORKERS) as pool, rows_to(predictions) as stream:
                for row in pool.map(predict, pairs):
                    if row["item_id"] in chosen:
                        append(stream, row)
                        written += 1
            predictions_ready = time.perf_counter()
    finally:
        loaded.close()
    ended = time.perf_counter()
    write(ctx.outputs["timing"], {
        "schema": "rsi.smol-opd-infer-timing/v1", "run_id": ctx.run_id, "panel": panel, "seed": ctx.seed,
        "candidate_sha256": ctx.candidate_sha256, "weights_sha256": read(ctx.inputs["witness"])["weights_sha256"],
        "limits": {"workers": EPISODE_WORKERS, "resident": loaded.resident_sessions, "tools": TOOL_SLOTS},
        **slots.snapshot(), "openenv": sandbox,
        "counts": {"scheduled_episodes": len(tasks) * DRAWS, "selected_questions": len(selected),
                   "draws_per_question": DRAWS, "predictions": written},
        "wall_seconds": {"model_load": loaded.model_ready - loaded.load_started,
                         "panel_to_predictions": predictions_ready - panel_started,
                         "reload_to_predictions": predictions_ready - loaded.load_started,
                         "reload_through_shutdown": ended - loaded.load_started},
    })


@contextmanager
def _native_grader():
    os.environ.setdefault("HOME", "/tmp")
    from data_analysis_env.server import grading

    # The pinned helper builds a clean child environment before importing FastMCP.
    if "HOME" not in grading.GRADER_ENV_ALLOWLIST:
        grading.GRADER_ENV_ALLOWLIST += ("HOME",)
    try:
        yield grading.grade_answer
    finally:
        grading._grader.close()


def score(ctx, panel, predictions, items):
    rows, selected = _panel_rows(ctx, "gold", panel)
    gold = {row["task_id"]: row for row in rows}
    pending = {(item, repeat) for item in selected for repeat in range(DRAWS)}
    rewards = []
    with _native_grader() as grade, rows_to(items) as stream:
        for row in read_rows(predictions):
            item, repeat = key = (row["item_id"], row["repeat"])
            if key not in pending:
                raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Unexpected or duplicate OPD prediction")
            pending.remove(key)
            value, method = grade(gold[item], row["text"])
            if method.startswith(("grader_error", "grader_timeout")):
                raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, "OPD CPU grader failed")
            rewards.append(value)
            append(stream, {"item_id": item, "repeat": repeat, "value": value})
        if pending:
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Missing frozen OPD predictions")
    witness_path = ctx.inputs["witness"]
    witness = from_dict(TrainWitness, read(witness_path))
    run = witness_path.parent
    return Evaluation(ctx.run_id, panel, witness.weights_sha256, str(predictions.relative_to(run)),
                      str(items.relative_to(run)), "success_rate", len(selected),
                      sum(rewards) / len(rewards), "public" if panel == "dev" else "sealed")
