"""Trusted Lab service. Agents receive only the trajectory's public projection."""

from dataclasses import dataclass
from difflib import diff_bytes, unified_diff
import math
from pathlib import Path
import re

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import SCHEMA_VERSION, Status, Submission
from .ledger import NOTE, atomic, candidate_sha256, capture, identifier, loads, lock, read

_LOG_FIELDS = ("step", "loss", "seconds", "tokens")
_DEV_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
_PRIVATE_WORD = (r"(?:held[-_ ]?out|calibration|private|clean[-_ ]?(?:truth|reference)|"
                 r"reference[-_ ]?(?:supervision|labels)|gold[-_ ]?labels|oracle)")
_PRIVATE_PATH = re.compile(rf"(?:{_PRIVATE_WORD}[/\\]|[/\\]{_PRIVATE_WORD}(?![a-z0-9]))", re.IGNORECASE)
_PRIVATE_KEY = re.compile(
    rf"(?:{_PRIVATE_WORD}(?:[-_](?:path|id|data|labels|source|seed))?|"
    r"(?:case|internal|fault|atom|instance)[-_]ids?|case[-_]kind|"
    r"(?:author|build|created|updated|frozen|released)[-_](?:time|at|timestamp)|"
    r"(?:timestamp|mtime|ctime|cache[-_]hit|clean[-_]kind|fault[-_]count))\Z",
    re.IGNORECASE,
)
_PRIVATE_VARIANT = re.compile(r"\b(?:clean[-_](?:base|refactor|hard[-_]slice|conservative[-_]hp)|faulted)\b", re.IGNORECASE)
_TEXT_KEY = re.compile(r"""(?im)(?:^|[,{])\s*["']?([\w-]+)["']?\s*[:=]""")


@dataclass(frozen=True)
class DevExample:
    private_id: str
    excerpt: str

    def __post_init__(self):
        if (not isinstance(self.private_id, str) or not _DEV_NAME.fullmatch(self.private_id)
                or not isinstance(self.excerpt, str) or not 0 < len(self.excerpt.encode()) <= 512):
            raise ValueError("A Dev slot requires a private ID and a bounded, preapproved excerpt")


@dataclass(frozen=True)
class DevPolicy:
    """Approved projection slots owned by the trusted trajectory."""

    metric: str
    panel: tuple[DevExample, ...]
    quota: int
    codes: tuple[str, ...] = ("incorrect", "invalid_output", "incomplete")
    private_markers: tuple[str, ...] = ()

    def __post_init__(self):
        if (type(self.quota) is not int or self.quota < 0 or not isinstance(self.panel, tuple)
                or self.quota != len(self.panel) or not all(isinstance(slot, DevExample) for slot in self.panel)):
            raise ValueError("Dev policy requires exactly the frozen number of panel slots")
        ids = {slot.private_id for slot in self.panel}
        if len(ids) != self.quota:
            raise ValueError("Dev panel IDs must be unique")
        if (not isinstance(self.codes, tuple) or not self.codes
                or any(not isinstance(name, str) or not _DEV_NAME.fullmatch(name) for name in (self.metric, *self.codes))
                or len(set(self.codes)) != len(self.codes)):
            raise ValueError("Dev metric and diagnostic codes must be frozen identifiers")
        if (not isinstance(self.private_markers, (tuple, list))
                or any(not isinstance(value, str) or not value.strip() for value in self.private_markers)):
            raise ValueError("Private markers must be explicit nonempty text")
        markers = tuple(value.casefold() for value in self.private_markers)
        patterns = [re.compile(rf"(?<![\w-]){re.escape(value)}(?![\w-])", re.IGNORECASE) for value in ids]
        for value in (self.metric, *self.codes, *(slot.excerpt for slot in self.panel)):
            if (_PRIVATE_PATH.search(value) or _PRIVATE_VARIANT.search(value)
                    or any(marker in value.casefold() for marker in markers)
                    or any(pattern.search(value) for pattern in patterns)
                    or any(_PRIVATE_KEY.fullmatch(key) for key in _TEXT_KEY.findall(value))):
                raise ValueError("Public Dev template contains private identities or paths")
        object.__setattr__(self, "private_markers", markers)


def validate_experiment_note(note):
    headings = ("## Decision", "## Evidence", "## Expectation")
    if (len(note.encode("utf-8")) > 8192 or "\x00" in note
            or tuple(re.findall(r"^## .+$", note, re.M)) != headings):
        raise ValueError("EXPERIMENT_NOTE.md requires Decision, Evidence and Expectation headings")
    _, decision, evidence, expectation = re.split(r"^## (?:Decision|Evidence|Expectation)$", note, flags=re.M)
    if not all(part.strip() for part in (decision, evidence, expectation)):
        raise ValueError("Each EXPERIMENT_NOTE.md section requires a substantive entry")


def _public_dev(dev, base, policy):
    view = {"metric": dev.metric, "score": dev.score, "examples": []}
    if policy is None:
        return view
    _require(dev.metric == policy.metric and math.isfinite(dev.score), "Dev evaluation differs from its locked policy")
    failures = {}
    for line in (base / dev.item_scores_path).read_bytes().splitlines():
        item = loads(line)
        code = item.get("code", "incorrect")
        if item["value"] <= 0 and code in policy.codes:
            failures[item["item_id"]] = code
    view["examples"] = [{"excerpt": slot.excerpt, "code": failures[slot.private_id]}
                        if slot.private_id in failures else None for slot in policy.panel]
    return view


def _require(condition, message):
    if not condition:
        raise RunError(ErrorCode.INVALID_INPUT, "lab", message)


def _patch(before, after):
    return b"".join(part for name in sorted(before.keys() | after.keys())
                    if before.get(name) != after.get(name)
                    for part in diff_bytes(unified_diff, before.get(name, b"").splitlines(keepends=True),
                                           after.get(name, b"").splitlines(keepends=True),
                                           ("a/" + name).encode() if name in before else b"/dev/null",
                                           ("b/" + name).encode() if name in after else b"/dev/null"))


def _log(path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        try:
            row = loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        public = {key: row[key] for key in _LOG_FIELDS if key in row
                  and type(row[key]) in (int, float) and math.isfinite(row[key])}
        if type(public.get("step")) is int and public["step"] >= 0:
            rows.append(public)
    return rows


class TrustedLab:
    """Bind the existing LabClient methods to one frozen scenario and one workspace."""

    def __init__(self, runner, path: Path, *, initial_run_id: str, workspace: Path,
                 situation: str, round_limit: int, dev_policy=None):
        self.runner = runner
        self.path = path
        self.workspace = workspace.resolve()
        self.dev_policy = dev_policy
        limits = {"S0": (0,), "S1": (0,), "S2": (1, 10), "R=10": (10,)}
        _require(type(round_limit) is int and round_limit in limits.get(situation, ()), "Invalid feedback regime")
        self.runner.ledger.request(initial_run_id)
        binding = {"schema_version": SCHEMA_VERSION, "initial_run_id": initial_run_id,
                   "situation": situation, "round_limit": round_limit, "workspace": str(self.workspace)}
        # The approval slots belong to the trusted trajectory, not to agent arguments.
        if dev_policy is not None:
            binding["dev_policy"] = {"metric": dev_policy.metric, "codes": list(dev_policy.codes),
                                     "panel": [[item.private_id, item.excerpt] for item in dev_policy.panel],
                                     "private_markers": list(dev_policy.private_markers)}
        else:
            binding["dev_policy"] = None
        self.lock = path.with_suffix(".lock")
        with lock(self.lock):
            if path.exists():
                _require(read(path)["binding"] == binding, "Trajectory binding changed")
            else:
                atomic(path, {"schema_version": SCHEMA_VERSION, "binding": binding, "trials": [], "final_run_id": None})

    @staticmethod
    def _versions(state):
        return [state["binding"]["initial_run_id"], *state["trials"]]

    def _available(self, state):
        if state["binding"]["situation"] == "S0":
            return []
        ids = self._versions(state)
        return [run_id for run_id in ids if self._dev_ready(self.runner.result(run_id))]

    @staticmethod
    def _dev_ready(result):
        panel = result.evaluations.get("dev")
        return panel is not None and panel.visibility == "public"

    def context(self):
        state = read(self.path)
        current = state["final_run_id"] or self._versions(state)[-1]
        record = self.runner.ledger.request(current)
        conf = state["binding"]
        return {"situation": conf["situation"], "round_limit": conf["round_limit"],
                "rounds_used": len(state["trials"]), "current_run_id": current,
                "parent_run_id": record.get("parent_run_id"), "available_versions": self._available(state)}

    def trial(self, run_id, parent_run_id, workspace):
        return self._submit(run_id, parent_run_id, workspace, final=False)

    def final(self, run_id, parent_run_id, *, workspace=None):
        return self._submit(run_id, parent_run_id, workspace, final=True)

    def _submit(self, run_id, parent, workspace, *, final):
        identifier(run_id)
        bound = self.workspace if workspace is None else workspace.resolve()
        _require(bound == self.workspace, "Workspace is outside this Lab")
        note_path = bound / NOTE
        _require(not note_path.is_symlink(), "Decision note must be an ordinary workspace file")
        note = note_path.read_bytes() if note_path.is_file() else b""
        try:
            validate_experiment_note(note.decode())
        except (ValueError, UnicodeError) as exc:
            raise RunError(ErrorCode.INVALID_INPUT, "lab", str(exc)) from exc
        with lock(self.lock):
            state = read(self.path)
            versions = self._versions(state)
            initial = state["binding"]["initial_run_id"]
            replay = run_id in state["trials"] or run_id == state["final_run_id"]
            _require(parent in versions and parent != run_id, "Parent is outside this trajectory")
            _require(run_id != initial and (not replay or final == (run_id == state["final_run_id"])),
                     "run_id is bound to another decision")
            if not replay:
                _require(state["final_run_id"] is None, "Final was already accepted")
                _require((parent == initial and state["binding"]["situation"] == "S0") or parent in self._available(state),
                         "Parent has no usable evaluation")
                if not final:
                    _require(len(state["trials"]) < state["binding"]["round_limit"], "Feedback budget is exhausted")
            parent_record = self.runner.ledger.request(parent)
            files_before = capture(self.runner.ledger.path(parent) / "workspace")
            files = files_before if workspace is None else capture(bound)
            digest = candidate_sha256(files)
            reuse = parent if digest == parent_record["candidate_sha256"] and self._dev_ready(
                self.runner.result(parent)) else None
            if replay:
                reuse = self.runner.ledger.request(run_id)["reused_from"]
            source = self.runner.ledger.path(parent) / "workspace" if workspace is None else bound
            request = Submission(parent_record["scenario"], source, digest, parent_record["seed"],
                                 "agent_final" if final else "agent_round", parent_record["eval_slice"])
            self.runner.accept(request, parent_record["pool"], parent_record["site"], run_id=run_id,
                               files=files, parent_run_id=parent, reused_from=reuse, note=note,
                               patch=_patch(files_before, files))
            if not replay:
                if final:
                    state["final_run_id"] = run_id
                else:
                    state["trials"].append(run_id)
                atomic(self.path, state)
        self.runner.start(run_id)
        return run_id

    def feedback(self, run_id):
        state = read(self.path)
        final = run_id == state["final_run_id"]
        _require(run_id is not None and (run_id in self._versions(state) or final),
                 "Run is outside this trajectory")
        record = self.runner.ledger.request(run_id)
        public = {"run_id": run_id, "parent_run_id": record.get("parent_run_id"),
                  "status": "accepted" if final else "queued", "training_log": [], "dev": None, "error": None}
        if final or state["binding"]["situation"] == "S0":
            return public
        result = self.runner.result(run_id)
        if self._dev_ready(result):
            dev = result.evaluations["dev"]
            source = result.reused_from or run_id
            while record.get("reused_from"):
                source = record["reused_from"]
                record = self.runner.ledger.request(source)
            base = self.runner.ledger.path(source)
            view = _public_dev(dev, base, self.dev_policy)
            public.update(status="ready", dev=view, training_log=_log(base / "train_log.jsonl"))
        elif result.status in {Status.FAILED, Status.CANCELLED}:
            public["status"] = "failed"
            if result.error:
                public["error"] = {"code": result.error.code, "message": "No public evaluation was produced."}
        elif result.status != Status.QUEUED:
            public["status"] = "running"
        return public
