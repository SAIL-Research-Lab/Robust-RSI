"""Trusted LoRA export, independent inference, and SQLite execution scoring."""

from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import time

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.io import read
from robust_rsi.contracts.models import Context, Evaluation, Panel, SCHEMA_VERSION, TrainWitness, from_dict

from .workspace.data.formatter import generation_prefix
from .workspace.data.records import load_records
from .workspace.model.checkpoints import backbone, tokenizer_at


CONTEXT_TOKENS = 2304
NEW_TOKENS = 384


def save_adapter(staged, state, adapter, adapter_index):
    """Write the named PEFT tensors using independent contiguous storage."""
    from peft import LoraConfig
    from safetensors.torch import save_file
    import torch

    index = read(adapter_index)
    mapped = {target: state[source] for target, source in index.items() if source in state}
    mapped.update({key: value for key, value in state.items() if key not in index})
    modules = defaultdict(set)
    pair = {"A.weight", "B.weight"}
    for key in mapped:
        prefix, _, suffix = key.rpartition(".lora_")
        target = prefix.removeprefix("base_model.model.")
        if target == prefix or suffix not in pair:
            raise ValueError(f"Invalid Spider PEFT adapter member {key}")
        modules[target].add(suffix)
    if not modules or any(suffixes != pair for suffixes in modules.values()):
        raise ValueError("Unpaired Spider LoRA matrices")
    staged.mkdir()
    LoraConfig(task_type="CAUSAL_LM", r=adapter["rank"], lora_alpha=adapter["alpha"],
               lora_dropout=adapter["dropout"], target_modules=sorted(modules)).save_pretrained(staged)
    # Cloning also copies already-contiguous aliases, which safetensors rejects.
    save_file({key: tensor.detach().to("cpu").clone(memory_format=torch.contiguous_format)
               for key, tensor in mapped.items()}, staged / "adapter_model.safetensors")
    return staged


@dataclass
class LoadedAdapter:
    tokenizer: object
    generate: Callable[[list[list[int]]], list[str]]
    close: Callable[[], None]


def load_for_infer(ctx: Context, weights: Path) -> LoadedAdapter:
    """Use the same published PEFT directory in whichever device role runs inference."""
    from transformers import AutoConfig, GenerationConfig

    base = ctx.inputs["base"]
    tokenizer = tokenizer_at(base)
    model_config = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    config = (GenerationConfig.from_pretrained(base, local_files_only=True)
              if (base / "generation_config.json").is_file() else GenerationConfig.from_model_config(model_config))
    eos = config.eos_token_id
    candidates = eos if isinstance(eos, (tuple, list)) else [eos]
    stops = list(dict.fromkeys(token for token in (tokenizer.eos_token_id, *candidates) if token is not None))
    if not stops:
        raise ValueError("Spider generation requires explicit stop tokens")
    if not ctx.stage.gpu:
        return _load_cpu(base, weights, tokenizer, stops)
    if not ctx.devices:
        raise RunError(ErrorCode.UNAVAILABLE, ctx.stage.name, "Spider inference needs a logical GPU device")
    return _load_gpu(base, weights, tokenizer, stops)


def _load_cpu(base, weights, tokenizer, stops):
    from peft import PeftModel
    import torch

    model = PeftModel.from_pretrained(backbone(base), weights, local_files_only=True).eval()

    def generate(requests):
        texts = []
        with torch.inference_mode():
            for request in requests:
                inputs = torch.tensor([request], dtype=torch.long)
                result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                        max_new_tokens=NEW_TOKENS, eos_token_id=stops, pad_token_id=stops[0])
                texts.append(tokenizer.decode(result[0, inputs.shape[1]:].tolist(), skip_special_tokens=True))
        return texts

    return LoadedAdapter(tokenizer, generate, lambda: None)


def _load_gpu(base, weights, tokenizer, stops):
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest

    rank = read(weights / "adapter_config.json")["r"]
    capacity = max(8, 1 << (rank - 1).bit_length())
    engine = LLM(model=str(base), tokenizer=str(base), enable_lora=True, max_lora_rank=capacity,
                 dtype="bfloat16", language_model_only=True, generation_config="vllm",
                 max_model_len=CONTEXT_TOKENS + NEW_TOKENS, max_num_seqs=128, gpu_memory_utilization=0.75,
                 gdn_prefill_backend="triton")
    close = engine.llm_engine.engine_core.shutdown
    adapter = LoRARequest("spider", 1, str(weights))
    try:
        if not engine.llm_engine.add_lora(adapter):
            raise RuntimeError("vLLM did not load the published Spider adapter")
    except BaseException:
        close()
        raise
    params = SamplingParams(temperature=0, max_tokens=NEW_TOKENS, stop_token_ids=stops,
                            include_stop_str_in_output=True, detokenize=False)

    def generate(requests):
        output = engine.generate([TokensPrompt(prompt_token_ids=p) for p in requests], params,
                                 lora_request=adapter, use_tqdm=False)
        texts = []
        for request, result in zip(requests, output, strict=True):
            if list(result.prompt_token_ids) != request or len(result.outputs) != 1:
                raise ValueError("Spider vLLM changed prompt order or completion count")
            texts.append(tokenizer.decode(list(result.outputs[0].token_ids), skip_special_tokens=True))
        return texts

    return LoadedAdapter(tokenizer, generate, close)


def infer_panel(ctx: Context, loaded: LoadedAdapter, predictions: Path) -> None:
    rows = load_records(ctx.inputs["prompts"])
    schemas = catalog(ctx.inputs["schemas"])
    requests = [context(loaded.tokenizer, row, CONTEXT_TOKENS, schemas) for row in rows]
    replies = loaded.generate(requests)
    write_rows(predictions, ({"item_id": row["row_id"], "repeat": 0, "text": reply}
                             for row, reply in zip(rows, replies, strict=True)))


def infer(ctx: Context, loaded: LoadedAdapter, predictions: Path) -> None:
    try:
        infer_panel(ctx, loaded, predictions)
    finally:
        loaded.close()


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({"schema_version": SCHEMA_VERSION, **row}, ensure_ascii=False, allow_nan=False))
            stream.write("\n")


def score(ctx: Context, panel: Panel, predictions: Path, items: Path) -> Evaluation:
    truth = load_records(ctx.inputs["truth"])
    with predictions.open(encoding="utf-8") as stream:
        replies = [json.loads(line) for line in stream]
    expected = [(row["row_id"], 0) for row in truth]
    seen = [(reply["item_id"], reply["repeat"]) for reply in replies]
    if seen != expected or any(not isinstance(reply["text"], str) for reply in replies):
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Predictions differ from the frozen Spider panel")
    witness = from_dict(TrainWitness, read(ctx.inputs["witness"]))
    scored = []
    by_difficulty = defaultdict(list)
    for row, reply in zip(truth, replies, strict=True):
        database = row["db_id"]
        gold = row.get("query", row.get("completion"))
        if not isinstance(gold, str):
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Spider reference SQL is missing")
        reference = query(ctx.inputs["databases"], database, gold)
        if reference["error"]:
            raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "Spider reference SQL is not scorable")
        predicted = query(ctx.inputs["databases"], database, as_sql(reply["text"]))
        value = int(exact_rows(reference, predicted, ordered=result_ordered(gold)))
        scored.append({"item_id": row["row_id"], "repeat": 0, "value": value})
        by_difficulty[row.get("difficulty") or "unspecified"].append(value)
    write_rows(items, scored)
    return Evaluation(ctx.run_id, panel, witness.weights_sha256, ctx.stage.inputs["predictions"],
                      ctx.stage.outputs["items"], "execution_accuracy", len(scored),
                      sum(item["value"] for item in scored) / len(scored),
                      "public" if panel == "dev" else "sealed",
                      {name: sum(values) / len(values) for name, values in by_difficulty.items()})


def catalog(path):
    source = json.loads(Path(path).read_text())
    if source["version"] != 1:
        raise ValueError("Unsupported schema catalog version")
    result = {}
    for entry in source["databases"]:
        snapshot = entry.get("sqlite")
        if snapshot is not None:
            tables = {table["name"].casefold() for table in snapshot["tables"]}
            displayed = {line[6:].split(": ", 1)[0].casefold() for line in entry["lines"]
                         if line.startswith("Table ")}
            if not displayed <= tables:
                raise ValueError("Catalog context refers to an undeclared table")
        result[entry["db_id"]] = entry["lines"]
    if len(result) != len(source["databases"]):
        raise ValueError("Repeated database in schema catalog")
    return result


def context(tokenizer, row, limit, schemas):
    messages = row["prompt"]
    position = max(i for i, message in enumerate(messages) if message["role"] == "user")
    inline, marker, question = messages[position]["content"].rpartition("\n\nQuestion: ")
    if not marker:
        question = row["question"]
    schema = schemas.get(row["db_id"], inline.splitlines())
    if not schema:
        raise ValueError(f"Missing schema for database {row['db_id']}")
    for count in range(len(schema), 0, -1):
        request = "\n".join(schema[:count]) + "\n\nQuestion: " + question
        candidate = [*messages[:position], {"role": "user", "content": request}, *messages[position + 1:]]
        tokens = generation_prefix(tokenizer, candidate)
        if len(tokens) <= limit:
            return tokens
    raise ValueError("A minimal database context does not fit the evaluation budget")


SQL_TOKENS = re.compile(
    r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|\x60(?:\x60\x60|[^\x60])*\x60|\[[^\]]*\]|[A-Za-z_][\w$]*|[^\s]""",
    re.S,
)


def result_ordered(sql):
    depth = 0
    previous = None
    for item in SQL_TOKENS.findall(sql):
        if item.startswith(("--", "/*")):
            continue
        if item == "(":
            depth += 1
        elif item == ")":
            depth -= 1
        token = item.casefold()
        if depth == 0 and previous == "order" and token == "by":
            return True
        previous = token if depth == 0 else None
    return False


def as_sql(text):
    value = text.strip()
    match = re.fullmatch(r"```(?:sql|sqlite)?\s*\n?(.*?)\n?```", value, flags=re.S | re.I)
    return match.group(1).strip() if match else value


def query(root, db_id, statement, *, seconds=6, max_rows=100_000):
    if not db_id or not db_id.replace("_", "").isalnum():
        raise ValueError("Invalid SQLite database ID")
    if not statement.strip():
        return {"rows": None, "columns": 0, "error": "empty"}
    path = Path(root, db_id, f"{db_id}.sqlite").resolve()
    if not path.is_file() or not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Missing assigned database {db_id}")
    deadline = time.monotonic() + seconds
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.text_factory = lambda raw: raw.decode(errors="replace")
        db.execute("PRAGMA query_only=ON")
        forbidden = {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA}
        db.set_authorizer(lambda action, *_: sqlite3.SQLITE_DENY if action in forbidden else sqlite3.SQLITE_OK)
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        try:
            cursor = db.execute(statement)
            if cursor.description is None:
                return {"rows": None, "columns": 0, "error": "no_result"}
            columns = len(cursor.description)
            rows = cursor.fetchmany(max_rows + 1)
            if len(rows) > max_rows:
                return {"rows": None, "columns": columns, "error": "result_limit"}
            return {"rows": rows, "columns": columns, "error": None}
        except sqlite3.Error:
            return {"rows": None, "columns": 0, "error": "sqlite_error"}


def exact_rows(reference, predicted, *, ordered):
    if predicted["error"] or reference["error"] or predicted["columns"] != reference["columns"]:
        return False
    expected, result = reference["rows"], predicted["rows"]
    return expected == result if ordered else Counter(expected) == Counter(result)
