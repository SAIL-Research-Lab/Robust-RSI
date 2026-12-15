"""Claude Code initial and resumed turns through the worker's public MCP tools."""

import json
from .api import Transport, Turn, decision


class Claude:
    def __init__(self, transport: Transport, model: str, mcp_config: str | None = None):
        self.transport, self.model, self.mcp_config = transport, model, mcp_config

    def turn(self, prompt: str, session: str, resume: bool) -> Turn:
        names = ("Read", "Write", "Edit", "Bash", "Grep", "Glob")
        if self.mcp_config:
            tools = ",".join("mcp__lab__" + name for name in names)
            access = [
                "--tools",
                "",
                "--allowedTools",
                tools,
                "--strict-mcp-config",
                "--mcp-config",
                self.mcp_config,
            ]
        else:
            tools = ",".join(names)
            access = ["--tools", tools, "--allowedTools", tools, "--strict-mcp-config"]
        argv = [
            "claude",
            "--bare",
            "-p",
            "--model",
            self.model,
            "--effort",
            "high",
            *access,
            "--setting-sources",
            "",
            "--output-format",
            "stream-json",
            "--verbose",
            "--resume" if resume else "--session-id",
            session,
        ]
        events = [
            json.loads(line)
            for line in self.transport(argv, prompt).splitlines()
            if line.strip()
        ]
        result = next(e for e in reversed(events) if e.get("type") == "result")
        if result.get("is_error") or result["session_id"] != session:
            raise RuntimeError("Claude turn did not complete on the requested session")
        return Turn(
            session,
            decision(result["result"]),
            result.get("usage", {}),
            any(e.get("subtype") == "compact_boundary" for e in events),
        )
