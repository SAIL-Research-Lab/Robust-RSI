"""Codex exec keeps the native thread ID for every resume."""

import json
from .api import Transport, Turn, decision


class Codex:
    def __init__(self, transport: Transport, model: str, config: list[str]):
        self.transport, self.model, self.config = transport, model, tuple(config)

    def turn(self, prompt: str, session: str, resume: bool) -> Turn:
        argv = [
            "codex",
            "exec",
            *(["resume"] if resume else []),
            "--json",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "-m",
            self.model,
        ]
        for setting in (*self.config, 'model_reasoning_effort="high"'):
            argv.extend(["-c", setting])
        if resume:
            argv.append(session)
        events = [
            json.loads(line)
            for line in self.transport([*argv, "-"], prompt).splitlines()
            if line.strip()
        ]
        native = next(
            (e["thread_id"] for e in events if e.get("type") == "thread.started"),
            session if resume else None,
        )
        if (
            not native
            or resume
            and native != session
            or not any(e.get("type") == "turn.completed" for e in events)
        ):
            raise RuntimeError("Codex turn did not complete on its original thread")
        message = next(
            e["item"]["text"]
            for e in reversed(events)
            if e.get("type") == "item.completed"
            and e["item"].get("type") == "agent_message"
        )
        usage = next((e["usage"] for e in reversed(events) if "usage" in e), {})
        return Turn(
            native,
            decision(message),
            usage,
            any(e.get("type") == "context.compacted" for e in events),
            usage_scope="session_total",
        )
