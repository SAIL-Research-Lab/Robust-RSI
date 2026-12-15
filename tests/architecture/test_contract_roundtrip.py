import json
from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest

from robust_rsi.contracts import models as m
from robust_rsi.contracts.errors import ErrorCode


def test_all_contracts_roundtrip():
    stage = m.Stage("opaque-name", "infer", ("train",), panel="heldout")
    observations = {"fit": [1.5, None, {"ok": True}]}
    witness = m.TrainWitness("r", "c", ["fit.py"], "weights", "w", 1, 0.0, observations=observations)
    evaluation = m.Evaluation("r", "heldout", "w", "pred", "items", "accuracy", 3, 1.0, "sealed")
    probe = m.Probe("r", "fit", "restored", "OK", "evidence")
    ledger = m.ComputeLedger("updates", "base", 1.0)
    error = m.Error(ErrorCode.UNAVAILABLE, "train", "retry")
    samples = [
        m.Submission("linear", Path("workspace"), "c", 42, "screen", "full"), stage,
        m.Context("r", "c", stage, 42, {"in": Path("data")}, {"out": Path("scores")}, (0,)),
        m.TrainOutput(Path("weights"), ["fit.py"], 1, observations=observations),
        witness, evaluation, probe, ledger, error,
        m.Result("r", "c", m.Status.SUCCEEDED, evaluations={"heldout": evaluation},
                 probes=[probe], compute=ledger, error=error, train_witness=witness),
    ]
    assert {type(obj) for obj in samples} == {cls for cls in vars(m).values() if is_dataclass(cls)}
    for obj in samples:
        wire = m.to_dict(obj)
        assert wire["schema_version"] == 2
        copy = m.from_dict(type(obj), json.loads(json.dumps(wire, allow_nan=False)))
        assert copy == obj
        for f in fields(obj):
            assert type(getattr(copy, f.name)) is type(getattr(obj, f.name))
    assert m.to_dict(stage)["depends_on"] == ["train"]
    assert m.from_dict(m.Stage, {"schema_version": 2, "name": "t", "operation": "train"}).panel is None
    with pytest.raises(ValueError):
        m.from_dict(m.Stage, {**m.to_dict(stage), "schema_version": 1})


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_observations_rejected_in_both_directions(invalid):
    output = m.TrainOutput(Path("weights"), [], 0)
    wire = m.to_dict(output)
    output.observations["loss"] = wire["observations"]["loss"] = [invalid]
    with pytest.raises(ValueError):
        m.to_dict(output)
    with pytest.raises(ValueError):
        m.from_dict(m.TrainOutput, wire)
