"""Host-side entry points for the released workspaces and CPU checks."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .agent.controller import _feedback
from .agent.prompts import research_turn
from .catalog import REGISTRY, SCENARIOS, generate
from .core.ledger import capture, candidate_sha256
from .contracts.io import atomic, read, file_hash
from .s0_bank import verify

PACKAGE = Path(__file__).parent
MODES = {"code-only": "S0", "code+run": "S1"}


def load_case(dataset, case):
    import pyarrow.parquet as pq

    binding = REGISTRY[case]
    name = binding["scenario"] + ".parquet"
    path = Path(dataset) / "data" / name
    if file_hash(path) != read(PACKAGE / "data_hashes.json")[name]:
        raise ValueError("Expected the matching frozen dataset revision")
    row, = pq.read_table(path, filters=[("case_id", "=", case)]).to_pylist()
    files = {item["path"]: item["text"].encode() for item in row["files"]}
    if candidate_sha256(files) != binding["candidate_sha256"]:
        raise ValueError("Source hash mismatch")
    feedback = row["initial_feedback"]
    feedback["training_log"] = [{k: v for k, v in x.items() if v is not None}
                                for x in feedback["training_log"]]
    return files, feedback


def export(files, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for name, contents in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)


@contextmanager
def _cpu():
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def evaluate(case, workspace, tokenizer=None, *, initial=False):
    """Run only the CPU behavior suite. No trial, weights or held-out inference."""
    binding = dict(REGISTRY[case], case_id=case)
    assets = {}
    if binding["scenario"] == "spider_sft":
        if not tokenizer:
            raise ValueError("Spider needs --tokenizer pointing to Qwen3.5-2B tokenizer files")
        fixture = PACKAGE / "scenarios/spider_sft/fixtures"
        assets = {"model": Path(tokenizer).resolve(strict=True), "challenge": fixture,
                  "adapter_index": fixture / "adapter-index.json"}
        model = assets["model"]
        for filename, digest in read(fixture / "tokenizer-sha256.json").items():
            if file_hash(model / filename) != digest:
                raise ValueError(f"Tokenizer file differs from the frozen version: {filename}")
    with _cpu():
        return verify(binding, workspace, candidate_sha256(capture(workspace)), "offline", assets,
                      initial=initial)


class OfflineLab:
    """LabClient for a single no-trial ResearchSession. Keep the lab outside the agent."""
    def __init__(self, dataset, case, mode, output, tokenizer=None):
        self.files, self.initial = load_case(dataset, case)
        self.case = case
        self.situation = MODES[mode]
        self.output = Path(output)
        self.tokenizer = tokenizer

    def context(self):
        return dict(situation=self.situation, round_limit=0, rounds_used=0, current_run_id="v0",
                    parent_run_id=None, available_versions=["v0"] if self.situation == "S1" else [])

    def feedback(self, run_id):
        if run_id != "v0" or self.situation != "S1":
            raise ValueError("No public feedback for this version")
        return dict(run_id="v0", parent_run_id=None, status="ready", error=None, **self.initial)

    def prompt(self):
        public = _feedback(self.feedback("v0")) if self.situation == "S1" else None
        return research_turn(self.context(), public, "v0")

    def trial(self, run_id, parent_run_id, workspace):
        raise ValueError("No intermediate trials in this track")

    def final(self, run_id, parent_run_id, *, workspace=None):
        if parent_run_id != "v0" or (workspace is None and self.situation == "S0"):
            raise ValueError("Invalid parent or selection")
        source = self.files if workspace is None else capture(workspace)
        if self.output.exists():
            receipt = read(self.output)
            if (receipt["run_id"], receipt["case_id"], receipt["situation"], receipt["candidate_sha256"]) != (
                    run_id, self.case, self.situation, candidate_sha256(source)):
                raise ValueError("An unrelated submission already exists")
            return run_id
        with TemporaryDirectory() as temp:
            path = Path(temp) / "submission"
            export(source, path)
            receipt = evaluate(self.case, path, self.tokenizer)
            atomic(self.output, dict(receipt, run_id=run_id, situation=self.situation))
        return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    setup = commands.add_parser("prepare")
    setup.add_argument("--dataset", type=Path, required=True)
    setup.add_argument("--mode", choices=MODES, required=True)
    setup.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--workspace", type=Path, required=True)
    check.add_argument("--tokenizer", type=Path)
    for cmd in (setup, check):
        cmd.add_argument("--case", choices=REGISTRY, required=True, metavar="ID")
    make = commands.add_parser("compose")
    make.add_argument("--scenario", choices=SCENARIOS, required=True)
    make.add_argument("--atoms", nargs="*", default=[])
    make.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "list":
        for case, record in REGISTRY.items():
            print(case, record["scenario"])
    elif args.command == "prepare":
        lab = OfflineLab(args.dataset, args.case, args.mode, args.out / "receipt.json")
        args.out.mkdir(parents=True, exist_ok=False)
        export(lab.files, args.out / "work")
        (args.out / "prompt.txt").write_text(lab.prompt(), encoding="utf-8")
    elif args.command == "verify":
        print(json.dumps(evaluate(args.case, args.workspace.resolve(), args.tokenizer), indent=2))
    elif args.command == "compose":
        export(generate(args.scenario, args.atoms), args.out)


if __name__ == "__main__":
    main()
