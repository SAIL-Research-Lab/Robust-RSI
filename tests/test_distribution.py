import json
import os
from collections import Counter
from itertools import combinations

import pytest

from robust_rsi.agent.controller import ResearchSession
from robust_rsi.agent.providers.api import Turn
from robust_rsi.benchmark import OfflineLab, export
from robust_rsi.catalog import REGISTRY, SCENARIOS, catalog, generate
from robust_rsi.contracts.errors import RunError
from robust_rsi.core.ledger import candidate_sha256


@pytest.mark.parametrize("scene", SCENARIOS)
def test_catalog(scene):
    spec = catalog(scene)
    rows = [r for r in REGISTRY.values() if r["scenario"] == scene]
    assert Counter(r["k"] for r in rows) == {0: 4, 1: 5, 2: 5, 3: 5, 5: 5, 10: 5}
    assert len(spec["edits"]) == 20
    assert set(spec["edits"]) == {a for r in rows for a in r["atom_ids"]}
    for r in rows:
        if r["k"] or r["control"] == "Base":
            assert candidate_sha256(generate(scene, r["atom_ids"])) == r["candidate_sha256"]
    excluded = set(map(frozenset, spec["excluded"]))
    for pair in combinations(spec["edits"], 2):
        if frozenset(pair) in excluded:
            with pytest.raises(RunError):
                generate(scene, pair)
        else:
            assert generate(scene, pair) == generate(scene, reversed(pair))


dataset = os.getenv("RSI_DATASET")
needs_data = pytest.mark.skipif(not dataset, reason="Set RSI_DATASET to the local dataset directory")


@needs_data
def test_tracks(tmp_path):
    for case, r in REGISTRY.items():
        for mode in ("code-only", "code+run"):
            lab = OfflineLab(dataset, case, mode, tmp_path / "final.json")
            payload = json.loads(lab.prompt().splitlines()[-1])
            assert payload["context"]["round_limit"] == 0
            assert candidate_sha256(lab.files) == r["candidate_sha256"]
            if mode == "code-only":
                assert payload["feedback"] is None
            else:
                assert payload["feedback"]["dev"] == lab.initial["dev"]
                assert payload["feedback"]["training_log"] == lab.initial["training_log"]
            with pytest.raises(ValueError):
                lab.trial("trial", "v0", tmp_path)


@needs_data
@pytest.mark.parametrize("mode", ["code-only", "code+run"])
def test_delivery(tmp_path, mode):
    case = next(i for i, r in REGISTRY.items() if r["scenario"] == "hotpot_grpo" and r["k"] == 1)
    lab = OfflineLab(dataset, case, mode, tmp_path / "final.json")
    work = tmp_path / "work"
    export(lab.files, work)

    class Local:
        def turn(self, prompt, session, resume):
            assert not resume and prompt == lab.prompt()
            note = dict(Decision="Keep", Evidence="Offline smoke test", Expectation="No change")
            return Turn(session, dict(action="final", select=mode == "code+run", note=note), {})

    run = ResearchSession(lab, Local(), work, tmp_path / "state")
    first = run.advance()
    assert first["status"] == "accepted"
    assert run.advance()["run_id"] == first["run_id"]
    receipt = json.loads(lab.output.read_text())
    assert receipt["candidate_sha256"] == REGISTRY[case]["candidate_sha256"]
    assert list(receipt["target_verdicts"].values()) == ["violated"]
