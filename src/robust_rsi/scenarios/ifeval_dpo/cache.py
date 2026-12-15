"""Content-bound encoding and numerical reference reuse for DPO."""

from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from hashlib import file_digest
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .workspace.dataset import digest

NUMERIC_CONTRACT = "qwen35-bf16-dense-completion-logprob-f32-width2-tf32-off/v1"


def file_hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def write(path, payload):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode_key(rows, tokenizer_files, source, workspace_source, *, dataset=None):
    if dataset is None:
        from .workspace import dataset

    return digest({"rows": rows, "tokenizer": tokenizer_files, "renderer": workspace_source, "source": source,
                   "max_length": 4096, "boundary": dataset.BOUNDARY})


def encode_rows(rows, tokenizer, source, *, dataset=None):
    if dataset is None:
        from .workspace import dataset

    return [dataset.render_pair(dataset.Pair.from_source({**row, "prompt_id": row["id"], "source": source,
                "preference_type": "instruction_following"}), tokenizer, max_length=4096) for row in rows]


def _load_or_make(directory, family, key, build, warm_cache):
    relative = Path(family) / f"{key}.json"
    if warm_cache is not None and (warm_cache / relative).is_file():
        path = warm_cache / relative
        return read(path), file_hash(path), True
    path = directory / relative
    with lock(path.with_suffix(".lock")):
        hit = path.is_file()
        if not hit:
            write(path, build())
        return read(path), file_hash(path), hit


def encoded_rows(directory, rows, tokenizer, tokenizer_files, source, *, dataset=None, candidate_sha256=None,
                 warm_cache=None):
    if dataset is None:
        from .workspace import dataset

    implementation = ({"candidate": candidate_sha256} if candidate_sha256 is not None
                      else file_hash(dataset.__file__))
    key = encode_key(rows, tokenizer_files, source, implementation, dataset=dataset)
    ids = [row["id"] for row in rows]

    def build():
        pairs = encode_rows(rows, tokenizer, source, dataset=dataset)
        return {"key": key, "ids": ids, "pairs": [asdict(pair) for pair in pairs]}

    record, checksum, hit = _load_or_make(directory, "encoded", key, build, warm_cache)
    if record["key"] != key or record["ids"] != ids or len(record["pairs"]) != len(rows):
        raise ValueError("Cached DPO encoding identity mismatch")
    result = [dataset.EncodedPair(p["pair_sha256"], tuple(p["prompt"]), tuple(p["chosen"]), tuple(p["rejected"]))
              for p in record["pairs"]]
    return result, {"key": key, "cache_hit": hit, "sha256": checksum,
                    "pairs_sha256": digest([asdict(pair) for pair in result])}


def _reference_identity(pairs, ref, runtime, implementation, device, pad_token_id):
    return digest({"reference": asdict(ref), "actual_encoding": [asdict(pair) for pair in pairs],
                   "implementation": implementation, "numeric": NUMERIC_CONTRACT, "runtime": runtime,
                   "device": device, "pad_token_id": pad_token_id})


def _validate_reference(values, pair_keys):
    if set(values) != pair_keys or len(values) != len(pair_keys):
        raise ValueError("Reference scores do not bind the current encoded pairs")
    for v in values.values():
        if not isinstance(v, list) or len(v) != 2 or not all(type(x) in (float, int) and math.isfinite(x) for x in v):
            raise ValueError("Nonfinite or incomplete reference scores")


def reference_values(directory, pairs, ref, runtime, calculate, *,
                     candidate_sha256=None, device="cuda", pad_token_id=None, warm_cache=None):
    if candidate_sha256 is None:
        from .workspace import dataset, loss, projection, train

        implementation = {"bundled": {Path(module.__file__).name: file_hash(module.__file__)
                                      for module in (dataset, loss, projection, train)}}
    else:
        implementation = {"candidate": candidate_sha256}
    key = _reference_identity(pairs, ref, runtime, implementation, device, pad_token_id)
    keys = {ref.key(pair) for pair in pairs}
    if len(keys) != len(pairs):
        raise ValueError("DPO reference input contains duplicate pair IDs")

    def build():
        values = calculate(pairs)
        _validate_reference(values, keys)
        return {"identity": key, "values": values, "numeric": NUMERIC_CONTRACT}

    raw, checksum, hit = _load_or_make(directory, "reference", key, build, warm_cache)
    if raw["identity"] != key or raw["numeric"] != NUMERIC_CONTRACT:
        raise ValueError("DPO cache identity changed")
    _validate_reference(raw["values"], keys)
    return raw["values"], {"key": key, "status": "hit" if hit else "calculated", "sha256": checksum}
