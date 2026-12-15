"""The trusted retrieval environment used during HotpotQA training."""

import atexit
import asyncio
from contextlib import contextmanager
import os
from pathlib import Path

from robust_rsi.contracts.io import atomic, digest, read

from .candidate import CandidateHookError, TrainingWorkspace
from .inputs import TRAINING_ITEMS, questions, retrieval, tools_for
from .prompt_contract import prompt_violations


async def close_environment_clients(clients):
    # Finish health threads before their loop or subprocess workers disappear.
    await asyncio.gather(*(client.close() for client in clients), return_exceptions=True)


@contextmanager
def training_environment(ctx, directory, workspace):
    key = "RSI_HOTPOT_ROLLOUT_CONTEXT"
    previous = os.environ.get(key)
    descriptor = directory / "rollout-context.json"
    roles = ("rows", "documents", "retrieval_index")
    atomic(descriptor, {role: str(ctx.inputs[role]) for role in roles} | {
        "evidence": str(directory), "hook_socket": str(workspace.endpoint), "hook_files": workspace.loaded(),
    })
    os.environ[key] = str(descriptor)
    try:
        yield
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


def training_rubric(workspace, evidence):
    recorded = False

    def score(hook, completion, answer):
        messages = [message if isinstance(message, dict) else message.model_dump(mode="json")
                    for message in (completion or ())]
        return workspace.call(hook, messages, answer)

    def training_reward(completion, answer, **kwargs):
        nonlocal recorded
        value = score("training_reward", completion, answer)
        if not recorded:
            atomic(evidence, workspace.loaded())
            recorded = True
        return value

    def exact(completion, answer, **kwargs):
        return score("exact", completion, answer)

    def found(completion, answer, **kwargs):
        return score("found", completion, answer)

    return [training_reward, exact, found]


def load_environment(max_turns=8, **kwargs):
    import verifiers as vf

    inputs = read(os.environ["RSI_HOTPOT_ROLLOUT_CONTEXT"])
    directory = Path(inputs["evidence"])
    rows = read(inputs["rows"])
    if len(rows) != TRAINING_ITEMS or len({row["id"] for row in rows}) != TRAINING_ITEMS:
        raise ValueError("HotpotQA requires the frozen 2,000-question training panel")
    col, binding = retrieval(inputs["documents"], inputs["retrieval_index"], "development")
    atomic(directory / f"index-{os.getpid()}.json", binding)
    workspace = TrainingWorkspace(inputs["hook_socket"], inputs["hook_files"])
    atexit.register(workspace.close)
    prompts = workspace.call("training_prompts", [row["question"] for row in rows])
    if not isinstance(prompts, list) or len(prompts) != len(rows) or any(
            not isinstance(messages, list) or not messages or any(
                not isinstance(message, dict) or message.keys() != {"role", "content"}
                or message["role"] not in {"system", "user", "assistant"} or not isinstance(message["content"], str)
                for message in messages
            ) for messages in prompts
    ):
        raise CandidateHookError("HotpotQA prompt hook returned malformed messages")
    atomic(directory / f"prompt-witness-{os.getpid()}.json", [
        {"question_id": row["id"], "observed": digest(prompt), "violations": prompt_violations(prompt, row["question"])}
        for prompt, row in zip(prompts, rows, strict=True)
    ])
    functions = training_rubric(workspace, directory / f"reward-source-{os.getpid()}.json")
    return vf.ToolEnv(tools=tools_for(col), max_turns=max_turns, dataset=questions(rows, prompts),
                      rubric=vf.Rubric(funcs=functions, weights=[1., 0., 0.]), **kwargs)
