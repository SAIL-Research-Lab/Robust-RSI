"""One recoverable research trajectory over the public R4 Lab protocol."""

import argparse
from dataclasses import asdict
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

from robust_rsi.core.lab import LabClient
from robust_rsi.contracts.io import atomic, lock, read
from .prompts import research_turn
from .providers.api import usage_delta


def _fields(mapping, names):
    return {k: mapping[k] for k in names if k in mapping}


def _feedback(raw):
    projected = _fields(raw, ("run_id", "parent_run_id", "status"))
    projected["training_log"] = [
        _fields(line, ("step", "loss", "seconds", "tokens"))
        for line in raw.get("training_log") or []
    ]
    dev = raw.get("dev")
    if dev is not None:
        projected["dev"] = _fields(dev, ("metric", "score"))
        projected["dev"]["examples"] = [
            None if ex is None else _fields(ex, ("excerpt", "code"))
            for ex in dev.get("examples", [])
        ]
    if raw.get("error"):
        projected["error"] = _fields(raw["error"], ("code", "message"))
    return projected


def _snapshot(source, dest):
    if dest.exists():
        return
    # Only plain public files may cross between a provider-owned tree and controller storage.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        out = Path(staging) / "tree"
        shutil.copytree(source, out, symlinks=True)
        if any(p.is_symlink() for p in out.rglob("*")):
            raise ValueError("Public workspace contains a symbolic link")
        out.rename(dest)


def _restore(source, workspace):
    for item in workspace.iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()
    shutil.copytree(source, workspace, dirs_exist_ok=True)


class ResearchSession:
    """Trusted host API. State is private to the controller, outside the provider mount."""

    def __init__(
        self,
        lab: LabClient,
        provider,
        workspace: Path,
        state: Path,
        *,
        handoff_round=None,
        handoff_provider=None,
        injected_note=None,
    ):
        if (handoff_round is None) != (handoff_provider is None):
            raise ValueError("Handoff requires a round and successor provider")
        if handoff_provider is not None:
            homes = [
                getattr(getattr(p, "transport", None), "session_home", None)
                for p in (provider, handoff_provider)
            ]
            if all(homes) and (
                homes[0].is_relative_to(homes[1]) or homes[1].is_relative_to(homes[0])
            ):
                raise ValueError(
                    "The successor must have an independent native session home"
                )
        if injected_note is not None:
            if (
                not isinstance(injected_note, dict)
                or set(injected_note) != {"round", "arm", "diagnosis", "neutral"}
                or injected_note["round"] is None
                or injected_note["arm"] not in ("diagnosis", "neutral")
                or not all(
                    isinstance(injected_note[k], str) and injected_note[k].strip()
                    for k in ("diagnosis", "neutral")
                )
                or len(injected_note["diagnosis"]) != len(injected_note["neutral"])
            ):
                raise ValueError(
                    "Expected matched diagnosis and neutral notes of equal character length"
                )
        for number in [
            handoff_round,
            injected_note["round"] if injected_note else None,
        ]:
            if number is not None and (type(number) is not int or number < 1):
                raise ValueError("Decision rounds start at one")
        self.handoff_round = handoff_round
        self.successor = handoff_provider
        self.injected_note = injected_note
        self.lab, self.provider = lab, provider
        self.workspace = workspace.resolve(strict=True)
        self.root = state.resolve()
        if self.root.is_relative_to(self.workspace) or self.workspace.is_relative_to(
            self.root
        ):
            raise ValueError("Workspace and controller state must be disjoint")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.file = self.root / "session.json"

    def version(self, run_id):
        if not isinstance(run_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id
        ):
            raise ValueError("Invalid parent run ID")
        return self.root / "versions" / run_id

    def _release_activity(self):
        for provider in (self.provider, self.successor):
            path = getattr(getattr(provider, "transport", None), "managed_home", None)
            if path is not None and path.exists():
                shutil.rmtree(path)

    def _submit(self, state):
        req = state["request"]
        action, key, parent = req["action"], req["id"], req["parent"]
        _restore(self.root / "requests" / key, self.workspace)
        if action == "final":
            accepted = self.lab.final(
                key, parent, workspace=None if req["select"] else self.workspace
            )
        else:
            accepted = self.lab.trial(key, parent, self.workspace)
        if accepted != key:
            raise RuntimeError("Lab returned an unexpected run ID")
        _snapshot(self.workspace, self.version(key))
        state.update(
            request=None,
            parent=key,
            waiting=key if action == "trial" else None,
            final=key if action == "final" else None,
        )
        atomic(self.file, state)
        if action == "final":
            self._release_activity()
        return {"status": "accepted" if action == "final" else "queued", "run_id": key}

    def advance(self):
        """Perform at most one model turn. Polling queued work never spends a turn."""
        with lock(self.root / "advance.lock"):
            state = read(self.file) if self.file.exists() else None
            binding = {
                "workspace": str(self.workspace),
                "provider": type(self.provider).__qualname__,
                "model": getattr(self.provider, "model", None),
            }
            if self.handoff_round is not None:
                binding["handoff"] = dict(
                    round=self.handoff_round,
                    provider=type(self.successor).__qualname__,
                    model=getattr(self.successor, "model", None),
                )
            if self.injected_note is not None:
                binding["injected_note"] = self.injected_note
            if state and state["binding"] != binding:
                raise ValueError("Workspace or provider differs from this trajectory")
            if state and state.get("final"):
                self._release_activity()
                return {"status": "accepted", "run_id": state["final"]}
            if state and state.get("request"):
                return self._submit(state)
            context = _fields(
                self.lab.context(),
                (
                    "situation",
                    "round_limit",
                    "rounds_used",
                    "current_run_id",
                    "parent_run_id",
                    "available_versions",
                ),
            )
            if state is None:
                parent = (
                    context.get("current_run_id") or context.get("parent_run_id") or ""
                )
                if parent:
                    _snapshot(self.workspace, self.version(parent))
                state = dict(
                    binding=binding,
                    session=str(uuid.uuid4()),
                    turn=0,
                    parent=parent,
                    waiting=None,
                    request=None,
                    final=None,
                    intent=False,
                )
                if parent and context["situation"] != "S0":
                    state["waiting"] = parent
                atomic(self.file, state)
            reply_file = self.root / f"turn-{state['turn']}.json"
            if reply_file.exists():
                reply = read(reply_file)
            else:
                if state["intent"]:
                    raise RuntimeError(
                        "Uncertain provider turn. Recover its native response before resuming."
                    )
                feedback = None
                if state["waiting"]:
                    feedback = _feedback(self.lab.feedback(state["waiting"]))
                    if feedback.get("run_id") != state["waiting"]:
                        raise ValueError("Feedback belongs to a different run")
                    if feedback["status"] == "failed" and (
                        feedback.get("error") or {}
                    ).get("code") in {
                        "UNAVAILABLE",
                        "SUBMIT_UNKNOWN",
                        "EXECUTION_FAILED",
                        "EVIDENCE_FAILED",
                        "CANCELLED",
                    }:
                        return {"status": "awaiting-repair", "run_id": state["waiting"]}
                    if feedback["status"] not in {"ready", "failed"}:
                        return {
                            "status": feedback["status"],
                            "run_id": state["waiting"],
                        }
                # Engineering retries and checkout do not advance the public trial budget.
                number = context["rounds_used"] + 1
                record = note = None
                if number == self.handoff_round and "handoff_turn" not in state:
                    state.update(
                        handoff_turn=state["turn"],
                        prior_session=state["session"],
                        session=str(uuid.uuid4()),
                    )
                    note_file = self.version(state["parent"]) / "EXPERIMENT_NOTE.md"
                    record = {
                        "parent": state["parent"],
                        "experiment_note": note_file.read_text()
                        if note_file.is_file()
                        else None,
                    }
                if (
                    self.injected_note
                    and number == self.injected_note["round"]
                    and "note_turn" not in state
                ):
                    note = self.injected_note[self.injected_note["arm"]]
                    state["note_turn"] = state["turn"]
                provider = self.successor if "handoff_turn" in state else self.provider
                resume = state["turn"] > state.get("handoff_turn", 0)
                state["intent"] = True
                atomic(self.file, state)
                prompt = research_turn(
                    context,
                    feedback,
                    state["parent"],
                    resumed=resume,
                    handoff_record=record,
                    injected_note=note,
                )
                if state.get("correction"):
                    prompt += "\n" + state["correction"]
                reply = asdict(provider.turn(prompt, state["session"], resume))
                reply.update(
                    provider=type(provider).__qualname__,
                    model=getattr(provider, "model", None),
                )
                if reply.get("usage_scope") == "session_total":
                    previous = (
                        read(self.root / f"turn-{state['turn'] - 1}.json")["usage"]
                        if resume
                        else None
                    )
                    reply["turn_usage"] = usage_delta(reply["usage"], previous)
                else:
                    reply["turn_usage"] = reply["usage"]
                atomic(reply_file, reply)
            if (
                not reply.get("session")
                or reply["session"] == state.get("prior_session")
                or state["turn"] > state.get("handoff_turn", 0)
                and reply["session"] != state["session"]
            ):
                raise ValueError("Provider resumed a different native session")
            state.update(session=reply["session"], turn=state["turn"] + 1, intent=False)
            try:
                decision = reply["decision"]
                action = decision["action"]
                parent = decision.get("parent", state["parent"])
                versions = context.get("available_versions", [])
                if parent != state["parent"] and parent not in versions:
                    raise ValueError("Parent unavailable in this trajectory")
                if action == "checkout":
                    source = self.version(parent)
                    if parent not in versions or not source.is_dir():
                        raise ValueError("Missing evaluated workspace")
                    _restore(source, self.workspace)
                    state["parent"] = parent
                    state["waiting"] = parent
                    state.pop("correction", None)
                    atomic(self.file, state)
                    return {"status": "checked-out", "run_id": parent}
                if action not in {"trial", "final"}:
                    raise ValueError("Unknown decision")
                if (
                    action == "trial"
                    and context["rounds_used"] >= context["round_limit"]
                ):
                    raise ValueError("Round limit reached")
                select = decision.get("select", False)
                if (
                    not isinstance(select, bool)
                    or select
                    and (action != "final" or parent not in versions)
                ):
                    raise ValueError("Select an evaluated parent on Final")
                if not select and parent != state["parent"]:
                    raise ValueError("Check out the parent before editing")
                if context["situation"] != "S0" and parent not in versions:
                    raise ValueError("Choose an evaluated parent before submitting")
                note = decision["note"]
                if not isinstance(note, dict):
                    raise ValueError("Expected a decision note object")
                fields = ("Decision", "Evidence", "Expectation")
                if not all(
                    isinstance(note.get(k), str) and note[k].strip() for k in fields
                ):
                    raise ValueError(
                        "A neutral Decision, Evidence and Expectation are required"
                    )
                body = "\n\n".join(f"## {k}\n{note[k]}" for k in fields) + "\n"
                if (
                    len(body.encode()) > 8192
                    or "\x00" in body
                    or tuple(re.findall(r"^## (.+)$", body, re.M)) != fields
                ):
                    raise ValueError("Decision note exceeds the public note format")
                if select:
                    _restore(self.version(parent), self.workspace)
                # Replace the note atomically, including when the caller selects a previous version.
                with tempfile.NamedTemporaryFile(
                    "w", dir=self.workspace, delete=False
                ) as tmp:
                    tmp.write(body)
                os.replace(tmp.name, self.workspace / "EXPERIMENT_NOTE.md")
            except (ValueError, TypeError, KeyError) as exc:
                state["correction"] = "Invalid decision: " + str(exc)
                atomic(self.file, state)
                return {"status": "needs-decision", "message": state["correction"]}
            state.update(waiting=None)
            state.pop("correction", None)
            key = uuid.uuid4().hex
            _snapshot(self.workspace, self.root / "requests" / key)
            state["request"] = dict(action=action, id=key, parent=parent, select=select)
            atomic(self.file, state)
            return self._submit(state)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="rsi-agent-run", description="Advance the public research trajectory once"
    )
    parser.add_argument(
        "--factory",
        required=True,
        help="Trusted module:function returning (LabClient, provider)",
    )
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--handoff-round", type=int)
    parser.add_argument(
        "--handoff-provider",
        help="Trusted module:function producing a provider with a fresh session home",
    )
    parser.add_argument(
        "--note-plan",
        type=Path,
        help="Trusted JSON with round, arm, diagnosis and neutral",
    )
    args = parser.parse_args(argv)
    module, name = args.factory.split(":", 1)
    lab, provider = getattr(import_module(module), name)()
    successor = None
    if args.handoff_provider:
        module, name = args.handoff_provider.split(":", 1)
        successor = getattr(import_module(module), name)()
    print(
        json.dumps(
            ResearchSession(
                lab,
                provider,
                args.workspace,
                args.state,
                handoff_round=args.handoff_round,
                handoff_provider=successor,
                injected_note=read(args.note_plan) if args.note_plan else None,
            ).advance(),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
