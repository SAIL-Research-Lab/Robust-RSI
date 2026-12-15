"""Native DeepSeek Harness SDK entry point, run inside the worker with its local model relay."""

import argparse
import json
from pathlib import Path
import sys

from .api import Transport, Turn, decision


class DSH:
    def __init__(self, transport: Transport, model: str, python="python3"):
        self.transport, self.model, self.python = transport, model, python

    def turn(self, prompt: str, session: str, resume: bool) -> Turn:
        args = [
            self.python,
            "-m",
            __name__,
            "--return-native-events",
            "resume" if resume else "start",
            session,
            self.model,
        ]
        data = json.loads(self.transport(args, prompt))
        if data["session"] != session:
            raise ValueError("DSH returned a different session")
        events = data["native_events"]
        answer = decision(data["response"])
        validate_native_turn(events, answer)
        return Turn(
            session,
            answer,
            data.get("usage", {}),
            data.get("compacted", False),
            native_events=events,
        )


def validate_native_turn(events, answer):
    # res.events is the SDK stream for this call, not a shared journal snapshot.
    messages = [i for i, event in enumerate(events) if event.get("type") == "assistant/message"]
    if messages:
        last = messages[-1]
        content = events[last]["data"]["message"]["content"]
        text = "".join(part["text"] for part in content if part.get("type") == "text")
        if (decision(text) == answer and
                any(event.get("type") == "turn/end" for event in events[last + 1:])):
            return
    raise ValueError("DSH decision lacks a complete matching native turn")


def turn_usage(events):
    # Canonical assistant/message events contain one completed inference step each.
    # The stream envelope may mirror the very same counters.
    steps = [
        e.get("data", {}).get("usage")
        for e in events
        if e.get("type") == "assistant/message"
    ]
    if not steps or any(not isinstance(step, dict) for step in steps):
        return {"steps": steps}
    totals = {
        k: sum(step[k] for step in steps)
        for k in steps[0]
        if all(type(step.get(k)) is int and step[k] >= 0 for step in steps)
    }
    return {"steps": steps, "totals": totals}


def main():
    from deepseek_harness import DeepSeekHarness

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "resume"))
    parser.add_argument("session")
    parser.add_argument("model")
    parser.add_argument("--return-native-events", action="store_true")
    parser.add_argument("--home", type=Path, default=Path.home() / "dsh")
    options = parser.parse_args()
    with DeepSeekHarness(
        profile="sdk-minimal",
        provider="deepseek-official",
        model=options.model,
        reasoning_effort="high",
        cwd=str(Path.cwd()),
        dsh_home=str(options.home),
        base_url="http://127.0.0.1:18080/v1",
        api_key="local-relay",
        initialize_timeout_seconds=60,
    ) as client:
        sess = (
            client.start_session if options.action == "start" else client.resume_session
        )(options.session)
        res = sess.run(sys.stdin.read())
        if res.finish_reason != "completed":
            raise RuntimeError(f"DSH stopped with {res.finish_reason}")
        events = [e for e in res.events if isinstance(e, dict)]
        print(
            json.dumps(
                dict(
                    session=res.session_id,
                    response=res.final_response,
                    **({"native_events": events} if options.return_native_events else {}),
                    usage=turn_usage(events),
                    compacted=any(
                        "compact" in str(e.get("type", "")).lower() for e in events
                    ),
                )
            )
        )


if __name__ == "__main__":
    main()
