"""Close a frozen inference panel from the native episode records."""

import json
import sys

from robust_rsi.contracts.errors import ErrorCode, RunError


# This is the verifier's stop after inspecting a returned assistant choice.
# Its other EmptyModelResponseError messages also cover missing service replies.
EMPTY_CHOICE = "Model returned no content and did not call any tools"


def _record(item, example, outcome, *, reason=None, stop=None, attempt=1):
    return {"item_id": item, "repeat": 0, "example_id": example, "attempt": attempt,
            "outcome": outcome, "stop_condition": stop, "reason": reason}


def _emit(ctx, records):
    for row in records:
        print(json.dumps({"event": "hotpot_eval_episode", "run_id": ctx.run_id,
                          "stage": ctx.stage.name, "panel": ctx.stage.panel, **row}, allow_nan=False),
              file=sys.stderr, flush=True)


def _terminal_text(completion):
    # ToolEnv renders the final model message at the tail, including when the
    # turn budget ends on a tool call. A missing tail is a collection failure.
    if not isinstance(completion, list) or not completion:
        return None
    last = completion[-1]
    fields = last if isinstance(last, dict) else getattr(last, "__dict__", {})
    if fields.get("role") != "assistant":
        return None
    if "content" in fields:
        text = fields["content"]
        return "" if text is None else text
    if fields.get("tool_calls") or fields.get("reasoning_content"):
        return ""
    return None


def batch_failure(ctx, sources, error, *, attempt):
    reason = {"error": type(error).__name__, "message": str(error)}
    _emit(ctx, (_record(row["info"]["hotpot_id"], key, "technical_failure", reason=reason, attempt=attempt)
                for key, row in sources.items()))


def close_panel(ctx, sources, results):
    """Accept one terminal choice per scheduled item, regardless of arrival order."""
    if not isinstance(results, list):
        batch_failure(ctx, sources, TypeError("HotpotQA evaluator lost its episode list"), attempt=1)
        raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, "HotpotQA evaluator lost its episode list")
    returned, predictions, records, identity_errors = {}, [], [], []
    for row in results:
        key = row.get("example_id") if isinstance(row, dict) else None
        source = sources.get(key) if type(key) is int else None
        if source is None or key in returned:
            kind = "UnexpectedEpisode" if source is None else "DuplicateEpisode"
            identity_errors.append(_record(source["info"]["hotpot_id"] if source else None, key,
                                           "evidence_failure", reason={"error": kind}))
            continue
        returned[key] = row
    for key, source in sources.items():
        item = source["info"]["hotpot_id"]
        row = returned.get(key)
        if row is None:
            records.append(_record(item, key, "technical_failure", reason={"error": "MissingEpisode"}))
            continue
        stop = row.get("stop_condition")
        info = row.get("info")
        if row.get("prompt") != source["prompt"] or not isinstance(info, dict) or info.get("hotpot_id") != item:
            identity_errors.append(_record(item, key, "evidence_failure", stop=stop,
                                           reason={"error": "EpisodeSourceMismatch"}))
            continue
        error = row.get("error")
        if (isinstance(error, dict) and error.get("error") == "EmptyModelResponseError"
                and error.get("error_chain_str") == "EmptyModelResponseError" and error.get("message") == EMPTY_CHOICE
                and stop == "has_error" and row.get("is_completed") is True):
            text, outcome, reason = "", "invalid_answer", error
        elif (error is not None or not isinstance(stop, str) or stop in {"has_error", "timeout_reached"}
              or row.get("is_completed") is not True):
            records.append(_record(item, key, "technical_failure", stop=stop,
                                   reason=error if error is not None else {"error": "IncompleteEpisode"}))
            continue
        else:
            text = _terminal_text(row.get("completion"))
            if not isinstance(text, str):
                records.append(_record(item, key, "technical_failure", stop=stop,
                                       reason={"error": "MissingCompletion"}))
                continue
            outcome, reason = ("answer", None) if text.strip() else ("invalid_answer", {"error": "EmptyAnswer"})
        records.append(_record(item, key, outcome, stop=stop, reason=reason))
        predictions.append({"item_id": item, "repeat": 0, "text": text})
    # Failure outputs never leave the guest. The native attempt log is the
    # durable evidence source for any panel that cannot publish predictions.
    _emit(ctx, records)
    _emit(ctx, identity_errors)
    if identity_errors:
        raise RunError(ErrorCode.EVIDENCE_FAILED, ctx.stage.name, "HotpotQA returned duplicate or mismatched episodes")
    if len(predictions) != len(sources):
        raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, "HotpotQA could not generate the full frozen panel")
    return predictions, records
