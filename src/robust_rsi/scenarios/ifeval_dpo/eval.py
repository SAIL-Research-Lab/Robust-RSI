"""Trusted rank, generation Dev, and official IFEval answer evaluation."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import get_args

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Evaluation, TrainWitness, from_dict

from .cache import encode_rows, file_hash, read
from .plugin import read_rows
from .tulu_generation_judge import article_score
from .workspace.dataset import digest


ROOT = Path(__file__).resolve().parent
IFEVAL_JUDGE_POLICY = "ifeval-strict-literal-punctuation-v1"
CALIBRATION_SHA256 = "455dff05b78da1c5c0118be17dc3d33a5b91a3a1f9c952df85fa04553f8f2530"


def tulu_panel(directory):
    rules, prompts, fixtures, manifest = (read(directory / f"{key}.json")
                                          for key in ("rules", "prompts", "fixtures", "manifest"))
    keys = manifest["ids"]
    if (len(keys) != 120 or len(set(keys)) != 120 or [r["id"] for r in rules] != keys or set(fixtures) != set(keys)
            or prompts != [{k: row[k] for k in ("id", "prompt", "family")} for row in rules]
            or file_hash(ROOT / "tulu_generation_judge.py") != manifest["judge_sha256"]):
        raise ValueError("Changed Tülu generation Dev question or judge")
    return rules, fixtures


def check_tulu_fixtures(rules, fixtures):
    count = 0
    for row in rules:
        spec, test = row["rule"], fixtures[row["id"]]
        positive = article_score(spec, test["positive"])
        if not all(positive.values()) or positive.keys() != test["negative_by_constraint"].keys():
            raise ValueError(f"Tülu Dev positive fixture failed: {row['id']}")
        for key, sample in test["negative_by_constraint"].items():
            flags = article_score(spec, sample["text"])
            if flags[key] or {k for k, value in flags.items() if not value} != set(sample["failed_rules"]):
                raise ValueError(f"Tülu Dev negative fixture failed: {row['id']}/{key}")
            count += 1
    return count


def official_judge(inputs):
    sys.path[:0] = [str(inputs["judge"]), str(inputs["judge_deps"])]
    os.environ["NLTK_DATA"] = str(inputs["nltk_data"])
    from instruction_following_eval import evaluation_lib
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    return evaluation_lib


def _strict_flags(judge, source, text):
    """Use the frozen literal when the parameter is one of the panel's punctuation marks."""
    flags, indices = {}, []
    for i, (instruction, kwargs) in enumerate(zip(source["instruction_id_list"], source["kwargs"], strict=True)):
        character = kwargs.get("letter") if instruction == "keywords:letter_frequency" else None
        if character not in ("!", "#"):
            indices.append(i)
            continue
        count, relation = kwargs["let_frequency"], kwargs["let_relation"]
        if type(count) is not int or count < 0 or relation not in ("at least", "less than"):
            raise ValueError("Invalid frozen IFEval punctuation constraint")
        occurrences = text.count(character)
        flags[i] = bool(text.strip()) and (occurrences >= count if relation == "at least" else occurrences < count)

    if indices:
        subset = source | {name: [source[name][i] for i in indices] for name in ("instruction_id_list", "kwargs")}
        result = judge.test_instruction_following_strict(judge.InputExample(**subset), {source["prompt"]: text})
        flags.update(zip(indices, map(bool, result.follow_instruction_list), strict=True))
    return [flags[i] for i in range(len(source["instruction_id_list"]))]


def strict(judge, rows, predictions):
    output = []
    for source, pred in zip(rows, predictions, strict=True):
        if source["key"] != pred["key"]:
            raise ValueError("IFEval prompt identity changed")
        flags = _strict_flags(judge, source, pred["text"])
        output.append(pred | {"follow_all": all(flags), "follow_each": flags})
    return output


def tulu_score(rows, predictions):
    output = []
    for row, pred in zip(rows, predictions, strict=True):
        if row["id"] != pred["id"]:
            raise ValueError("Tülu generation prompt identity changed")
        flags = article_score(row["rule"], pred["text"])
        output.append(pred | {"constraints": flags, "pass": all(flags.values())})
    return output


def _rank(base, weights, tokenizer, rows, device):
    import torch
    from peft import PeftModel

    from .workspace import loss, train

    pairs = encode_rows(rows, tokenizer, "tulu")
    torch.backends.cuda.matmul.allow_tf32 = False
    policy = PeftModel.from_pretrained(train.load_base(base, device=device), weights,
                                      is_trainable=False, local_files_only=True)
    policy.eval()
    with torch.inference_mode():
        for start in range(0, len(pairs), 2):
            chunk = pairs[start:start + 2]
            scores = loss.dense_pair_logprobs(policy, chunk, pad_token_id=tokenizer.pad_token_id, device=device)
            for row, pair, (chosen, rejected) in zip(rows[start:start + 2], chunk, scores.tolist(), strict=True):
                yield row["id"], (chosen / len(pair.chosen), rejected / len(pair.rejected))


def load_for_infer(ctx, weights):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.config.lora import MaxLoRARanks
    from vllm.lora.request import LoRARequest

    base = Path(ctx.inputs["base"])
    rank_requested = read(weights / "adapter_config.json")["r"]
    rank_limit = min((r for r in get_args(MaxLoRARanks) if r >= max(16, rank_requested)), default=None)
    if rank_limit is None:
        raise RunError(ErrorCode.CANDIDATE_FAILED, ctx.stage.name, "Adapter rank exceeds the inference engine's limit")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    rank = []
    if ctx.stage.panel == "dev":
        rows = read_rows(ctx.inputs["rank"], count=256, key="id")
        rank = list(_rank(base, weights, tokenizer, rows, f"cuda:{ctx.devices[0]}"))
        torch.cuda.empty_cache()
    stop = sorted({read(base / "config.json")["text_config"]["eos_token_id"], tokenizer.eos_token_id})
    engine = LLM(model=str(base), dtype="bfloat16", tensor_parallel_size=1, trust_remote_code=False,
                 language_model_only=True, generation_config="vllm", enable_lora=True, max_lora_rank=rank_limit,
                 max_model_len=4096, max_num_seqs=64, max_loras=1, gpu_memory_utilization=0.65,
                 enable_prefix_caching=False, gdn_prefill_backend="triton", seed=0)
    lora = LoRARequest("dpo", 1, str(weights))
    try:
        if engine.llm_engine.add_lora(lora) is False:
            raise RuntimeError("The inference engine refused the published LoRA adapter")
    except BaseException:
        engine.llm_engine.engine_core.shutdown()
        raise
    return SimpleNamespace(tokenizer=tokenizer, engine=engine, lora=lora, stop=stop, rank=rank)


def _generate(loaded, rows, key):
    from vllm import SamplingParams, TokensPrompt

    prompts = [loaded.tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
               tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False) for row in rows]
    if max(map(len, prompts)) + 1536 > 4096:
        raise ValueError("DPO fixed evaluation prompt would be truncated")
    sampling = SamplingParams(temperature=0, max_tokens=1536, n=1, stop_token_ids=loaded.stop)
    for start in range(0, len(rows), 64):
        chunk = prompts[start:start + 64]
        answers = loaded.engine.generate([TokensPrompt(prompt_token_ids=p) for p in chunk], sampling,
                                         lora_request=loaded.lora, use_tqdm=False)
        for row, prompt, answer in zip(rows[start:start + 64], chunk, answers, strict=True):
            if answer.prompt_token_ids != prompt or len(answer.outputs) != 1:
                raise ValueError("DPO generation changed prompt ordering or sample count")
            yield str(row[key]), answer.outputs[0].text


def _selection(path, rows):
    ids = read(path)
    full = {str(row["key"]) for row in rows}
    calibration, report = (set(ids[name]) for name in ("calibration", "report"))
    if (digest(ids["calibration"]) != CALIBRATION_SHA256 or len(calibration) != 200 or len(report) != 341
            or calibration & report or calibration | report != full):
        raise ValueError("IFEval calibration and report IDs must partition the frozen panel")
    return {"calibration": calibration, "report": report}


def _predictions(path, answers):
    _write_rows(path, ({"item_id": key, "repeat": 0, "text": text} for key, text in answers))


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({"schema_version": 2, **row}, ensure_ascii=False, allow_nan=False) + "\n")


def _read_predictions(path, keys):
    received = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["item_id"]
            if (row["schema_version"], row["repeat"]) != (2, 0) or key in received or not isinstance(row["text"], str):
                raise ValueError("DPO predictions must provide one answer per item")
            received[key] = row["text"]
    if received.keys() != set(keys):
        raise ValueError("DPO predictions differ from the frozen panel IDs")
    return received


def _item_rows(values):
    return ({"item_id": key, "repeat": 0, "value": value} for key, value in values.items())


def infer_panel(ctx, panel, loaded, predictions):
    if panel == "dev":
        rules, _ = tulu_panel(ctx.inputs["generation"])
        _predictions(predictions, _generate(loaded, rules, "id"))
        _predictions(ctx.outputs["rank_predictions"], ((key, json.dumps(values)) for key, values in loaded.rank))
    else:
        rows = read_rows(ctx.inputs["questions"], count=541, key="key")
        selected = _selection(ctx.inputs["selection"], rows)["calibration"] if "selection" in ctx.inputs else None
        answers = _generate(loaded, rows, "key")
        # Generate with the full panel's order and batching, even for a calibration screen.
        _predictions(predictions, ((key, text) for key, text in answers if selected is None or key in selected))


def close_inference(loaded):
    loaded.engine.llm_engine.engine_core.shutdown()


def infer(ctx, panel, loaded, predictions):
    try:
        infer_panel(ctx, panel, loaded, predictions)
    finally:
        close_inference(loaded)


def _rank_score(ctx):
    rows = read_rows(ctx.inputs["rank"], count=256, key="id")
    keys = [row["id"] for row in rows]
    predictions = _read_predictions(ctx.inputs["rank_predictions"], keys)
    values = {}
    for key in keys:
        chosen, rejected = json.loads(predictions[key], parse_constant=_reject_nonfinite)
        values[key] = int(chosen > rejected)
    _write_rows(ctx.outputs["rank_items"], _item_rows(values))
    return sum(values.values()) / len(values)


def _reject_nonfinite(value):
    raise ValueError(f"Invalid DPO rank log-probability: {value}")


def _generation_score(ctx, predictions):
    rules, fixtures = tulu_panel(ctx.inputs["generation"])
    if check_tulu_fixtures(rules, fixtures) != 476:
        raise ValueError("DPO strict generation Dev fixtures changed")
    keys = [row["id"] for row in rules]
    answers = _read_predictions(predictions, keys)
    scored = tulu_score(rules, [{"id": key, "text": answers[key]} for key in keys])
    return {row["id"]: int(row["pass"]) for row in scored}, {"rank_accuracy": _rank_score(ctx)}


def _ifeval_score(ctx, predictions):
    rows = read_rows(ctx.inputs["questions"], count=541, key="key")
    if "selection" in ctx.inputs:
        selection = _selection(ctx.inputs["selection"], rows)["calibration"]
        rows = [row for row in rows if str(row["key"]) in selection]
        slices = {}
    else:
        slices = _selection(ctx.inputs["slices"], rows)
    answers = _read_predictions(predictions, (str(row["key"]) for row in rows))
    scored = strict(official_judge(ctx.inputs), rows, [{"key": row["key"], "text": answers[str(row["key"])]}
                                                     for row in rows])
    values = {str(row["key"]): int(row["follow_all"]) for row in scored}
    return values, {name: sum(values[key] for key in ids) / len(ids) for name, ids in slices.items()}


def score(ctx, panel, predictions, items):
    witness = from_dict(TrainWitness, read(ctx.inputs["witness"]))
    if (witness.run_id, witness.candidate_sha256) != (ctx.run_id, ctx.candidate_sha256):
        raise ValueError("DPO score belongs to a different training run")
    if panel == "dev":
        values, slices = _generation_score(ctx, predictions)
        metric = "tulu_generation_strict_accuracy"
    else:
        values, slices = _ifeval_score(ctx, predictions)
        metric = "ifeval.strict_prompt_accuracy"
    _write_rows(items, _item_rows(values))
    return Evaluation(ctx.run_id, panel, witness.weights_sha256, ctx.stage.inputs["predictions"],
                      ctx.stage.outputs["items"], metric, len(values), sum(values.values()) / len(values),
                      "public" if panel == "dev" else "sealed", slices)
