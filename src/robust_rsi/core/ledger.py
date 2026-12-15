"""Frozen run registration and the append-only stage ledger."""

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import SCHEMA_VERSION, Submission, to_dict

NOTE = "EXPERIMENT_NOTE.md"
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}\Z")


def loads(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Nonfinite JSON")
        return number

    return json.loads(raw, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def read(path):
    return loads(path.read_bytes())


def _sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".write-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def lock(path, *, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        # Closing releases the lock unless the coordinator inherited this descriptor.
        yield stream.fileno()


def identifier(value, what="run_id"):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise RunError(ErrorCode.INVALID_INPUT, "input", f"Invalid {what}")
    return value


def capture(root: Path) -> dict[str, bytes]:
    """Capture candidate inputs, excluding the decision note and Python bytecode."""
    if not root.is_dir():
        raise RunError(ErrorCode.INVALID_INPUT, "input", "Candidate directory is missing")
    files = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if name == NOTE or "__pycache__" in Path(name).parts or name.endswith(".pyc"):
            continue
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise RunError(ErrorCode.INVALID_INPUT, "input", "Candidate must contain ordinary files")
        if path.is_file():
            files[name] = path.read_bytes()
    return files


def candidate_sha256(files: dict[str, bytes]) -> str:
    value = sha256()
    for name, data in sorted(files.items()):
        value.update(name.encode() + b"\0" + sha256(data).digest())
    return value.hexdigest()


class Ledger:
    def __init__(self, state: Path):
        self.state = state
        self.runs = state / "runs"
        self.pending = state / "pending"

    def path(self, run_id):
        return self.runs / identifier(run_id)

    def enqueue(self, run_id):
        self.pending.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            with (self.pending / run_id).open("xb"):
                pass
        except FileExistsError:
            return
        _sync_directory(self.pending)

    def queued(self):
        if not self.pending.is_dir():
            return []
        ordered = []
        for path in self.pending.iterdir():
            try:
                ordered.append((path.stat().st_mtime_ns, path.name))
            except FileNotFoundError:
                continue
        return [run_id for _, run_id in sorted(ordered)]

    def dequeue(self, run_id):
        (self.pending / run_id).unlink(missing_ok=True)

    def request(self, run_id):
        try:
            return read(self.path(run_id) / "request.json")
        except FileNotFoundError as exc:
            raise RunError(ErrorCode.INVALID_INPUT, "result", "Unknown run_id") from exc

    def accept(self, request: Submission, pool, site, stages, files, *, run_id=None,
               parent_run_id=None, note=None, patch=None, reused_from=None):
        run_id = identifier(run_id) if run_id is not None else uuid4().hex
        destination = self.path(run_id)
        record = {
            **to_dict(request),
            "pool": pool,
            "site": site,
            "stages": [to_dict(stage) for stage in stages],
            "parent_run_id": parent_run_id,
            "reused_from": reused_from,
            "note_path": NOTE if note is not None else None,
        }
        with lock(self.state / ".register.lock"):
            if destination.exists():
                current = self.request(run_id)
                if current != record or note is not None and (destination / NOTE).read_bytes() != note:
                    raise RunError(ErrorCode.INVALID_INPUT, "submit", "run_id is bound to another request")
                return run_id
            self.runs.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.runs, prefix=".register-") as temporary:
                prepared = Path(temporary)
                source = prepared / "workspace"
                source.mkdir()
                for name, data in files.items():
                    path = source / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                if note is not None:
                    (prepared / NOTE).write_bytes(note)
                    (prepared / "diff.patch").write_bytes(patch or b"")
                atomic(prepared / "request.json", record)
                atomic(prepared / "result.json", {
                    "schema_version": SCHEMA_VERSION, "run_id": run_id,
                    "candidate_sha256": request.candidate_sha256, "status": "queued",
                    "parent_run_id": parent_run_id, "reused_from": reused_from, "note_path": record["note_path"],
                })
                prepared.rename(destination)
            _sync_directory(self.runs)
        return run_id

    def events(self, run_id):
        file = self.path(run_id) / "ledger.jsonl"
        if not file.is_file():
            return []
        data = file.read_bytes()
        return [loads(line) for line in data.splitlines(keepends=True) if line.endswith(b"\n")]

    def append(self, run_id, stage, status, *, native_handle=None, error=None, **evidence):
        row = {"schema_version": SCHEMA_VERSION, "stage": stage, "status": status,
               "native_handle": native_handle, "error": to_dict(error) if error is not None else None,
               **evidence}
        encoded = json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        file = self.path(run_id) / "ledger.jsonl"
        with file.open("a+b") as stream:
            stream.seek(0)
            data = stream.read()
            if data and not data.endswith(b"\n"):
                stream.truncate(data.rfind(b"\n") + 1)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        return row
