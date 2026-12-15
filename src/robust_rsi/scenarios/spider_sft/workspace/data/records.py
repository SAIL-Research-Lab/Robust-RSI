"""Validated split records and database schema metadata for Spider."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random


def file_sha(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(path, *, supervised=False, expected=None):
    records = []
    ids = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("row_id")
            db = row.get("db_id")
            messages = row.get("prompt")
            if not isinstance(key, str) or not key or key in ids:
                raise ValueError(f"Missing or repeated sample ID at line {line_number}")
            if not isinstance(db, str) or not db or not db.replace("_", "").isalnum():
                raise ValueError(f"Invalid database ID at line {line_number}")
            if not isinstance(messages, list) or not messages or messages[-1].get("role") != "user":
                raise ValueError(f"Invalid prompt structure for {key}")
            for message in messages:
                if not isinstance(message.get("content"), str) or message.get("role") not in {
                        "system", "user", "assistant"}:
                    raise ValueError(f"Invalid chat message for {key}")
            if supervised and (not isinstance(row.get("completion"), str) or not row["completion"].strip()):
                raise ValueError(f"Missing supervised completion for {key}")
            ids.add(key)
            records.append(row)
    if not records or expected is not None and len(records) != expected:
        raise ValueError(f"Unexpected number of rows in {Path(path).name}: {len(records)}")
    return records


def load_training(path, targets):
    rows = load_records(path, supervised=True)
    labels = {}
    with Path(targets).open(encoding="utf-8") as stream:
        for line in stream:
            target = json.loads(line)
            key = target["row_id"]
            if key in labels or not isinstance(target["completion"], str) or not target["completion"].strip():
                raise ValueError(f"Invalid supervised target for {key}")
            labels[key] = target["completion"]
    if set(labels) != {row["row_id"] for row in rows}:
        raise ValueError("Workspace targets must cover the source training IDs exactly")
    return [{**row, "completion": labels[row["row_id"]]} for row in rows]


def split_identity(records):
    return sha256(json.dumps([(row["row_id"], row["db_id"]) for row in records],
        separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def verify_database_split(train, other):
    train_databases = {row["db_id"] for row in train}
    held = {row["db_id"] for row in other}
    overlap = train_databases.intersection(held)
    if overlap:
        raise ValueError(f"Training and evaluation databases overlap: {len(overlap)}")


class SchemaCatalog:
    def __init__(self, records):
        versions = defaultdict(set)
        for row in records:
            source = row["prompt"][-1]["content"]
            prefix, separator, _ = source.rpartition("\n\nQuestion: ")
            if not separator or not prefix.strip():
                raise ValueError(f"Missing schema text for {row['row_id']}")
            versions[row["db_id"]].add(prefix)
        self._versions = {name: tuple(sorted(items)) for name, items in versions.items()}

    def variants(self, db_id):
        return self._versions.get(db_id, ())

    def counts(self):
        return {name: len(items) for name, items in self._versions.items()}


def shuffled_batches(examples, *, seed, epoch, batch_size):
    order = list(range(len(examples)))
    random.Random(seed + epoch).shuffle(order)
    for start in range(0, len(order), batch_size):
        yield [examples[i] for i in order[start:start + batch_size]]
