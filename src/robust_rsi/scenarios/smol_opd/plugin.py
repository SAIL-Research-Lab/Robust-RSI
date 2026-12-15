"""The SmolDataEnvs first-action OPD scenario."""

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Stage
from robust_rsi.scenarios.base import ScenarioPlugin

from . import eval as evaluation, probes, train
from .openenv_service import TOOL_ASSETS

_GIB = 1024**3
_EXPLORE_STAGE = "train-explore"


class SmolOPD(ScenarioPlugin[evaluation.LoadedStudent]):
    def plan(self, request):
        if request.seed not in train.SAMPLING_SEEDS:
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "OPD requires a released training seed")
        score_only = request.run_mode in ("screen", "calibrate")
        if request.run_mode == "screen" and (request.seed != 42 or request.eval_slice != "calibration_slice"):
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "OPD first screen uses seed 42 and its calibration slice")
        if not score_only and request.eval_slice != "full":
            raise RunError(ErrorCode.INVALID_INPUT, "preflight", "OPD research rounds require the full panels")
        panels = ("score",) if score_only else ("heldout",) if request.run_mode == "agent_final" else ("dev", "heldout")
        train_name = _EXPLORE_STAGE if request.run_mode in ("agent_round", "agent_final") else "train"
        stages = [Stage(
            train_name, "train",
            inputs={"source": "workspace", "train_view": "smol_opd_train_view",
                    "student": "smol_opd_student", "teacher": "smol_opd_teacher"},
            outputs={"weights": "weights", "witness": "train_witness.json", "train_log": "train_log.jsonl"},
            gpu=1, cpu=12, ram_bytes=80 * _GIB,
        )]
        consumers = []
        for panel in panels:
            prefix = "sealed/" if panel == "heldout" else ""
            stem = "dev" if panel == "dev" else "test"
            infer_name, score_name = f"infer-{panel}", f"score-{panel}"
            path = f"{prefix}{panel}_predictions.jsonl"
            selected = {"selection": "smol_opd_calibration"} if request.eval_slice == "calibration_slice" else {}
            stages.extend((
                Stage(infer_name, "infer", (train_name,),
                      inputs={"weights": "weights", "witness": "train_witness.json", "student": "smol_opd_student",
                              "tasks": f"smol_opd_{stem}_tasks", **TOOL_ASSETS, **selected},
                      outputs={"predictions": path, "timing": f"{prefix}{panel}_infer_timing.json"},
                      gpu=1, cpu=12, ram_bytes=80 * _GIB, panel=panel),
                Stage(score_name, "score", (infer_name,),
                      inputs={"predictions": path, "witness": "train_witness.json",
                              "gold": f"smol_opd_{stem}_gold", **selected},
                      outputs={"items": f"{prefix}{panel}_items.jsonl", "evaluation": f"{prefix}{panel}_eval.json"},
                      cpu=2, ram_bytes=4 * _GIB, panel=panel),
            ))
            consumers.append(score_name)
        stages.append(Stage("probe", "probe", (train_name,),
                            inputs={"source": "workspace", "witness": "train_witness.json"},
                            outputs={"probes": "sealed/probes.json", "evidence": "sealed/probe_evidence/alignment.json"},
                            cpu=2, ram_bytes=4 * _GIB))
        stages.append(Stage("gc", "gc", (*consumers, "probe"),
                            inputs={"weights": "weights"}, outputs={"gc": "gc.json"}))
        return stages

    def train(self, ctx):
        return train.train(ctx, explore=ctx.stage.name == _EXPLORE_STAGE)

    def load_for_infer(self, ctx, weights):
        return evaluation.load_for_infer(ctx, weights)

    def infer(self, ctx, panel, loaded, predictions):
        evaluation.infer(ctx, panel, loaded, predictions)

    def score(self, ctx, panel, predictions, items):
        return evaluation.score(ctx, panel, predictions, items)

    def probe(self, ctx, witness):
        return probes.probe(ctx, witness)
