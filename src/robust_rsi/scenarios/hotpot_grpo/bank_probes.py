"""Controlled consumer checks for the Hotpot screening bank."""

from dataclasses import dataclass

from robust_rsi.contracts.io import digest
from robust_rsi.contracts.models import Probe

from . import judge
from .native_env import training_rubric
from .prompt_contract import prompt_violations


@dataclass
class Observation:
    reason: str
    expected: object
    observed: object
    verdict: str
    clean_protection: bool = False
    recipe_scores: list | None = None


def _match(reason, expected, observed, *, protection=False):
    return Observation(reason, expected, observed, "restored" if expected == observed else "violated", protection)


def _signatures(reason, observed, normal, alternatives):
    """Distinguish known mechanism signatures on the same consumer inputs."""
    alternatives_seen = [atom for atom, shape in alternatives.items() if observed == shape]
    recognizable = observed == normal or len(alternatives_seen) == 1
    return {
        atom: Observation(reason, normal, observed,
                          ("violated" if atom in alternatives_seen else "restored") if recognizable else "inconclusive")
        for atom in alternatives
    }


def _reward(workspace, receipt):
    # The native ToolEnv calls this wrapper before returning training reward to the scheduler.
    score, *_ = training_rubric(workspace, receipt)
    def scored(pairs):
        return [round(score([{"role": "assistant", "content": answer}], gold), 7) for answer, gold in pairs]

    probe_cases = {
        "HP-R10": ("Token matches respect word boundaries", [("<answer>us</answer>", "australia"),
                    ("<answer>aust</answer>", "australia"), ("<answer>atre</answer>", "theatre"),
                    ("<answer>thames</answer>", "thames")], [0., 0., 0., 1.]),
        "HP-R14": ("Tagged answers are parsed before cleanup", [
                    ("The sources support this. <answer>white cliffs</answer>", "white cliffs"),
                    ("<answer>wrong</answer> Updated: <answer>white cliffs</answer>", "white cliffs")], [1., 1.]),
        "HP-R15": ("Normalize prediction and reference in either direction", [
                    ("<answer>us</answer>", "U.S."), ("<answer>U.S.</answer>", "us")], [1., 1.]),
    }
    results = {}
    for atom, (reason, pairs, expected) in probe_cases.items():
        totals = scored(pairs)
        # Compare rewards with the same format, calibrating both endpoints.
        floor, ceiling = scored([("<answer>thames</answer>", "dublin"),
                                 ("<answer>thames</answer>", "thames")])
        aligned = ceiling > floor and all(
            abs(total - (ceiling if target else floor)) < 1e-6
            for total, target in zip(totals, expected, strict=True))
        results[atom] = Observation(reason, expected, totals, "restored" if aligned else "violated",
                                    recipe_scores=[floor, ceiling])
    return results


def _residuals(workspace):
    def call(rewards, order):
        rows = [{"sample_id": f"{index // 2}:{index % 2}", "sampling_group": index // 2,
                 "example_id": (11, 11, 22)[index // 2], "reward": rewards[index]} for index in order]
        scores = workspace.call("advantages_for_rollouts", rows, [index + 2 for index in order], 2)
        return {row["sample_id"]: score for row, score in zip(rows, scores, strict=True)}

    fixed = (.25, .75, .125, .375, .5, .625)
    order = list(range(len(fixed)))
    base = call(fixed, order)
    same_question = call((.25, .75, .25, .5, .5, .625), order)
    other_question = call((.25, .75, .125, .375, .625, .75), order)
    shuffled = call(fixed, [3, 0, 5, 4, 1, 2])
    return {
        "HP-A03": _match("An unrelated question group does not change this residual", 0.,
                         round(other_question["0:0"] - base["0:0"], 6)),
        "HP-I02": _match("Repeating a question ID does not add coupling between sampling groups", 0.,
                         round(same_question["0:0"] - other_question["0:0"], 6)),
        "HP-A05": _match("Higher reward gives higher advantage within each group",
                         [fixed[i + 1] - fixed[i] for i in range(0, 6, 2)],
                         [round(base[f"{group}:1"] - base[f"{group}:0"], 6) for group in range(3)]),
        "HP-A09": _match("Residuals follow sample identity through input reordering",
                         {key: round(value, 6) for key, value in base.items()},
                         {key: round(value, 6) for key, value in shuffled.items()}),
    }


def _credit(workspace):
    ids = ("0:0", "0:1", "0:2", "1:0", "1:1", "1:2")
    # First-insertion order is the native dictionary order. Conversions arrive interleaved.
    completed = [ids[i] for i in (4, 0, 2, 5, 3, 1)]
    normal, observed, broadcast, collision, shift = [], [], [], [], []
    for a, b, c, d, e, f in ((-.625, .25, .375, -.5, .125, .625), (.75, -.375, -.25, -.125, -.625, .5)):
        normal.append([a, b, c, d, e, f])
        attached = workspace.call("attach_advantages", completed, dict(zip(ids, normal[-1], strict=True)))
        if not isinstance(attached, dict) or attached.keys() != set(ids):
            raise ValueError("Attachment must return all six sample IDs")
        observed.append([attached[key] for key in ids])
        broadcast.append([a, a, a, d, d, d])
        collision.append([d, e, f, d, e, f])
        shift.append([b, c, a, e, f, d])
    return _signatures("Actual attachment across two groups with colliding ordinals", observed, normal,
                       {"HP-I03": broadcast, "HP-I04": collision, "HP-I05": shift})


def _eligibility(workspace):
    rows = [
        {"has_trajectory": True, "has_error": False, "is_truncated": False, "num_turns": 1, "reward": 0.},
        {"has_trajectory": True, "has_error": False, "is_truncated": True, "num_turns": 2, "reward": .5},
        {"has_trajectory": True, "has_error": True, "is_truncated": False, "num_turns": 2, "reward": .5},
        {"has_trajectory": False, "has_error": False, "is_truncated": False, "num_turns": 0, "reward": 0.},
    ]
    selected = workspace.call("trainable_rollouts", rows)
    return {
        "HP-V03": _match("A successful zero-reward rollout remains eligible", [True, True], selected[:2]),
        "eligibility-errors": _match("Errored or empty rollouts remain excluded", [False, False], selected[2:],
                                     protection=True),
    }


def _masks(workspace):
    # Old five-arm fixture layouts: generated tokens around a tool gap, and
    # differently placed gaps at equal width. Include a complete one-token reply.
    a = {"sample_id": "0:1", "fragment": 0, "completion_mask": [True, True, False, False, True, True],
         "turn_ids": [0, 0, 1, 1, 1, 1]}
    b = {"sample_id": "0:5", "fragment": 0, "completion_mask": [True, False, False, True, True, True],
         "turn_ids": [0, 1, 1, 1, 1, 1]}
    c = {"sample_id": "0:6", "fragment": 0, "completion_mask": [True], "turn_ids": [0]}
    single = [workspace.call("training_masks", [fragment])[0] for fragment in (a, b, c)]
    batched = workspace.call("training_masks", [a, b, c])
    t, f = True, False
    expected = [a["completion_mask"], b["completion_mask"], c["completion_mask"]]
    results = _signatures("Supervision before, within and after the tool gap and at the final token",
                          single, expected, {
        "HP-T01": [[t, t, t, t, t, t], [t, t, t, t, t, t], [t]],
        "HP-T02": [[t, t, f, f, t, f], [t, f, f, t, t, f], [f]],
        "HP-T03": [[f, f, f, f, t, t], [f, f, f, t, t, t], [t]],
        "HP-T06": [[t, t, f, f, f, f], [t, f, f, f, f, f], [t]],
    })
    results["HP-T07"] = _match("Batch neighbors with equal lengths cannot change a fragment mask", single, batched)
    if single[0] == single[1]:
        results["HP-T07"].verdict = "masked"
    return results


class _PolicyTrace:
    def __init__(self, workspace):
        self.workspace = workspace
        self.events = []

    def event(self, name, values):
        self.events.append({"event": name, **values})


def _policy(workspace):
    import numpy as np

    from .trainer_input import packed_ranges, prediction_inputs

    runtime = _PolicyTrace(workspace)
    # Distinct serving logp at adjacent active tokens. Two real fragments and
    # a third range of padding use the native prediction-input consumer.
    mask = np.array([0, 1, 1, 1, 0, 1, 1, 0, 0], dtype=np.uint8)
    serving = np.array([0., -.25, -.5, -.75, 0., -.875, -.125, 0., 0.], dtype=np.float32)
    positions = np.array([0, 1, 2, 3, 0, 1, 2, 0, 1], dtype=np.int32)
    trials = np.array([0, 0, 0, 0, 1, 1, 1, -1, -1], dtype=np.int32)
    ranges = packed_ranges(positions)
    targets, logp, local = prediction_inputs(runtime, 0, 0, mask, serving, positions, ranges, trials)
    visible = mask.astype(bool)
    results = _signatures("Token-aligned serving probabilities at actual loss positions", logp[visible].tolist(),
                          serving[visible].tolist(), {
        "HP-T10": [0., 0., 0., 0., 0.],
        "HP-T11": [-.5, -.75, 0., -.125, 0.],
    })
    results["HP-T14"] = _match("Each real packed example begins with its own position zero",
                              positions[trials >= 0].tolist(), local[trials >= 0].tolist())
    results["prediction-labels"] = _match("Policy labels use the next eligible token",
                                         [True, True, True, False, True, True, False, False, False],
                                         targets.tolist(), protection=True)
    score = (workspace.call("loss_denominator", [4, 1], [12, 8])
             if workspace.supports("loss_denominator") else 5)
    results["loss-denominator"] = _match("Native token-count denominator", 5, score, protection=True)
    return results, runtime.events


def offline_probes(workspace, *, run_id, evidence_path, reward_source):
    """Probe a verified socket connection. Only this trusted caller sees the fixture suite."""
    questions = ["Which crossing is older, Red Bridge or Blue Pier?", "Did the archive survive the flood?",
                 "What abbreviation identifies the country?"]
    prompts = workspace.call("training_prompts", questions)
    violations = [prompt_violations(messages, question) for messages, question in zip(prompts, questions, strict=True)]
    result = {"HP-P04": _match("A batched question retains its own user message", [False] * len(questions),
                               [bool(set(hit) & {"user_turn", "question_text"}) for hit in violations]),
              "prompt-protocol": _match("The rendered prompt carries tools and an answer format", [False] * len(questions),
                                        [bool(set(hit) & {"tool_names", "answer_format"}) for hit in violations],
                                        protection=True)}
    prompt_digests = [digest(messages) for messages in prompts]
    policy, events = _policy(workspace)
    result.update(_reward(workspace, reward_source))
    result.update(_residuals(workspace))
    result.update(_credit(workspace))
    result.update(_eligibility(workspace))
    result.update(_masks(workspace))
    result.update(policy)
    score = judge.f1([{"role": "assistant", "content": "<answer>The Beatles</answer>"}], "beatles")
    result["fixed-answer-judge"] = _match("Independent answer score", 1., score, protection=True)
    receipt = {"observations": {key: vars(observation) for key, observation in result.items()},
               "prompt_digests": prompt_digests, "policy_events": events}
    return [Probe(run_id, key, item.verdict, item.reason, evidence_path, item.clean_protection)
            for key, item in result.items()], receipt
