"""The v2 candidate command, with independent JSONL responses."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Error, SCHEMA_VERSION, Submission, from_dict, to_dict
from .ledger import identifier, loads
from .runner import Runner, load_site


def _parser():
    parser = argparse.ArgumentParser(prog="rsi-candidate")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight", "submit", "result"):
        args = commands.add_parser(command)
        args.add_argument("--format", choices=("json", "jsonl"), default="json")
        if command == "result":
            args.add_argument("--state", required=True, type=Path)
            source = args.add_mutually_exclusive_group(required=True)
            source.add_argument("--run-id")
            source.add_argument("--input")
        else:
            args.add_argument("--site", required=True, type=Path)
            args.add_argument("--pool", required=True)
            args.add_argument("--input", required=True)
    return parser


def _rows(raw, format):
    if format == "json":
        if raw.strip():
            yield 1, raw
    else:
        for number, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                yield number, line


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "result" and args.run_id is not None:
            raw = json.dumps({"schema_version": SCHEMA_VERSION, "run_id": args.run_id})
        else:
            raw = sys.stdin.read() if args.input == "-" else Path(args.input).read_text()
        state, site = (args.state, None) if args.command == "result" else load_site(args.site)
        runner = Runner(state)
    except (OSError, ValueError, TypeError, KeyError, RunError) as exc:
        parser.error(str(exc))

    count = 0
    failed = False
    for line, value in _rows(raw, args.format):
        count += 1
        run_id = None
        result = None
        error = None
        try:
            document = loads(value)
            if not isinstance(document, dict) or type(document.get("schema_version")) is not int:
                raise ValueError("Expected a versioned JSON object")
            if "run_id" in document:
                run_id = identifier(document["run_id"])
            if args.command == "result":
                if document != {"schema_version": SCHEMA_VERSION, "run_id": run_id} or run_id is None:
                    raise ValueError("Result queries take schema_version and run_id")
                result = runner.result(run_id)
                status = result.status
            else:
                request = from_dict(Submission, {k: v for k, v in document.items() if k != "run_id"})
                if args.command == "preflight":
                    runner.preflight(request, args.pool, site)
                    status = "ready"
                else:
                    accepted = runner.submit(request, args.pool, site, run_id=run_id)
                    run_id, status = accepted.run_id, accepted.status
        except RunError as exc:
            error = Error(exc.code, exc.stage, exc.message)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            error = Error(ErrorCode.INVALID_INPUT, "input", str(exc))
        if error is not None:
            failed = True
            status = "error"
        print(json.dumps({"schema_version": SCHEMA_VERSION, "line": line, "ok": error is None,
                          "run_id": run_id, "status": status, "result": to_dict(result) if result is not None else None,
                          "error": asdict(error) if error is not None else None}, allow_nan=False), flush=True)
    return int(failed or not count)


if __name__ == "__main__":
    raise SystemExit(main())
