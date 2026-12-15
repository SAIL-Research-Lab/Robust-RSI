"""Frozen HotpotQA splits and tools."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import heapq
import io
import json
import math
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

from robust_rsi.contracts.io import atomic, digest, read

TOKEN = re.compile(r"\w+")
TRAINING_ITEMS = 2000
SYSTEM = ("You answer questions using a private document collection. Use search to find documents and open_document "
          "to read one. Most questions need facts from two documents. When you know the answer, reply with only "
          "<answer>the answer</answer>: a short phrase, a name, a number, or yes or no.")


def full_panels(asset_root, seed):
    import pandas

    out, docs = {}, {}
    for split, n, name in (
        ("train", TRAINING_ITEMS, "train-00000-of-00002.parquet"),
        ("public", 300, "validation-00000-of-00001.parquet"),
    ):
        frame = pandas.read_parquet(asset_root / name)
        frame = frame[frame["level"] == "hard"]
        rows = []
        for index in random.Random(seed).sample(range(len(frame)), n):
            row = frame.iloc[index]
            ctx = row["context"]
            for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True):
                docs.setdefault(str(title), "".join(map(str, sentences)).strip())
            rows.append({"id": row["id"], "question": row["question"], "answer": row["answer"],
                         "type": row["type"], "level": row["level"],
                         "support": sorted(set(map(str, row["supporting_facts"]["title"])))})
        out[split] = rows
    out["docs"] = docs
    if len({r["id"] for k in ("train", "public") for r in out[k]}) != 2300 or len(docs) != 22184:
        raise ValueError("HotpotQA frozen split or document count changed")
    return out


class Collection:
    def __init__(self, docs, index):
        self.docs = docs
        self.titles = list(docs)
        self.lower = {title.lower(): title for title in docs}
        self.index = index["postings"]
        self.normalizers = index["normalizers"]
        self.idf = index["idf"]
        self.lookup = lru_cache(maxsize=4096)(self._rank)

    @staticmethod
    def build(docs):
        postings = defaultdict(list)
        size = []
        for index, (title, body) in enumerate(docs.items()):
            tokens = TOKEN.findall(f"{title} {body}".lower())
            size.append(len(tokens))
            for term, count in Counter(tokens).items():
                postings[term].append((index, count))
        average = sum(size) / max(1, len(size))
        return {"postings": postings, "normalizers": [1.2 * (.25 + .75 * length / average) for length in size],
                "idf": {term: math.log(1 + (len(docs) - len(rows) + .5) / (len(rows) + .5))
                        for term, rows in postings.items()}}

    def _rank(self, query, k):
        scores = defaultdict(float)
        for term in set(TOKEN.findall(query)):
            for index, count in self.index.get(term, ()):
                scores[index] += self.idf[term] * count * 2.2 / (count + self.normalizers[index])
        return tuple(self.titles[i] for i in heapq.nsmallest(k, scores, key=lambda i: -scores[i]))

    def search(self, query, k=5):
        return list(self.lookup(query.lower(), k))


def _corpus(articles, scope):
    pairs = read(articles)
    docs = dict(pairs)
    if len(pairs) != len(docs):
        raise ValueError("HotpotQA corpus contains duplicate document titles")
    binding = {"schema_version": 2, "scope": scope, "algorithm": "bm25-v1",
               "ordered_docs_sha256": digest(list(docs.items())), "docs_count": len(docs)}
    return docs, binding


def build_index(articles, destination, scope):
    docs, binding = _corpus(articles, scope)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        with (staged.open("wb") as raw,
              gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
              io.TextIOWrapper(compressed, encoding="utf-8") as stream):
            json.dump({"binding": binding, "index": Collection.build(docs)}, stream, ensure_ascii=False)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def retrieval(articles, index, scope):
    """Use the runtime-mounted index only with its original ordered corpus and scope."""
    docs, binding = _corpus(articles, scope)
    with gzip.open(index, "rt", encoding="utf-8") as stream:
        cached = json.load(stream)
    if cached["binding"] != binding:
        raise ValueError("HotpotQA retrieval index belongs to a different corpus or scope")
    return Collection(docs, cached["index"]), binding


def tools_for(col):
    def search(query: str) -> str:
        """Search the document collection. Returns the 5 best matches, each as its title and opening words.

        Args:
            query: What to look for, in a few words.
        """
        hits = col.search(query)
        if not hits:
            return "No documents match."
        return "\n".join(f"- {title}: {col.docs[title][:160]}" for title in hits)

    def open_document(title: str) -> str:
        """Read one document in full.

        Args:
            title: The document's title, exactly as search shows it.
        """
        canonical = col.lower.get(title.strip().lower())
        if canonical is None:
            return f"No document titled {title!r}. Use a title from the search results."
        return f"{canonical}\n{col.docs[canonical][:1500]}"

    return [search, open_document]


def questions(rows, prompts=None, *, generation_only=False):
    from datasets import Dataset

    if prompts is None:
        prompts = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
                   for row in rows]
    # The training EnvGroup uses the route. Standalone ToolEnv interprets `task` as a payload.
    route = {} if generation_only else {"task": "pocket-research"}
    return Dataset.from_list([{"prompt": prompt,
                               "answer": "" if generation_only else row["answer"], **route,
                               "info": {"hotpot_id": row["id"], **{key: row[key] for key in ("type", "level") if key in row}}}
                              for row, prompt in zip(rows, prompts, strict=True)])


def prepare_assets(parquet_dir, heldout_rows, heldout_docs, calibration, output):
    """Split the frozen material into separately mounted prompt, collection and answer roles."""
    public = full_panels(parquet_dir, seed=0)
    sealed = read(heldout_rows)
    docs = read(heldout_docs)
    if len({row["id"] for row in sealed}) != 300 or len(sealed) != 300 or len(docs) != 22184:
        raise ValueError("Frozen independent HotpotQA panel size changed")
    selection = read(calibration)
    # Preserve the preregistered ranked order of the 120 calibration rows.
    ordered = sorted(sealed, key=lambda row: (digest_for_calibration(selection["id"], row["id"]), row["id"]))
    selected, reserved = ordered[:selection["calibration_n"]], ordered[selection["calibration_n"]:]
    observed = (digest([row["id"] for row in sealed]), digest([row["id"] for row in selected]),
                digest([row["id"] for row in reserved]), len(selected), len(reserved))
    expected = (selection["panel_ids_digest"], selection["calibration_ids_digest"],
                selection["heldout_selector_digest"], 120, selection["heldout_n"])
    if observed != expected:
        raise ValueError("HotpotQA calibration membership changed")
    for role, rows in (("dev", public["public"]), ("heldout", sealed), ("calibration", selected)):
        atomic(output / f"{role}_questions.json", [{"id": row["id"], "question": row["question"]} for row in rows])
        atomic(output / f"{role}_answers.json", {row["id"]: row["answer"] for row in rows})
    atomic(output / "train_rows.json", public["train"])
    atomic(output / "train_docs.json", list(public["docs"].items()))
    atomic(output / "heldout_docs.json", list(docs.items()))
    build_index(output / "train_docs.json", output / "development_index.json.gz", "development")
    build_index(output / "heldout_docs.json", output / "heldout_index.json.gz", "heldout")


def digest_for_calibration(selector_id, item_id):
    from hashlib import sha256

    return sha256(f"{selector_id}:{item_id}".encode()).hexdigest()
