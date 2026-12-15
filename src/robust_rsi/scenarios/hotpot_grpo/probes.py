"""Adjudicate HotpotQA mechanisms from the native consumer's observations."""

from collections import defaultdict
from math import fsum, isclose

from robust_rsi.contracts.io import atomic, read
from robust_rsi.contracts.models import Probe

from . import judge
from .bank_probes import offline_probes as offline_probes


ELIGIBILITY = {
    "eligibility-truncated": lambda row: row.get("is_truncated") is True,
    "eligibility-single-turn": lambda row: row.get("num_turns") == 1,
    "eligibility-zero-reward": lambda row: row.get("reward") == 0,
}
POLICY = {
    "labels": ("changed_targets", "label_shift"),
    "logprobs": ("changed_inference", "separate_logprobs"),
    "positions": ("changed_positions", "position_reset"),
}


def identity(row):
    return row["step"], row["sample_id"]


def differs(left, right):
    return left is not None and right is not None and not isclose(left, right, abs_tol=2e-7)


def contrast(values):
    return len(values) >= 2 and differs(min(values), max(values))


class Trace:
    def __init__(self, rows):
        self.rows = rows
        self.returns = {identity(row): row for row in rows.get("rollout-returns", [])}
        self.credited = {identity(row): row for row in rows.get("advantages-consumed", [])}
        self.consumed = defaultdict(list)
        self.inactive = {key for key, row in self.credited.items()
                         if row.get("eligible") is False or row.get("valid") is False}
        for row in rows.get("trainer-input", []):
            key = identity(row)
            if row.get("valid") is True:
                self.consumed[key].append(row)
            elif row.get("valid") is False:
                self.inactive.add(key)
        self.inactive.difference_update(self.consumed)

    def prompted(self):
        audited = {(row["question_id"], row["observed"]): row["violations"]
                   for row in self.rows.get("prompt-witness", [])
                   if row.get("observed") and isinstance(row.get("violations"), list)}
        for key, row in self.returns.items():
            audit_key = row.get("question_id"), row.get("prompt_sha256")
            if audit_key in audited:
                yield key, audited[audit_key]

    def groups(self):
        groups = defaultdict(dict)
        for key, row in self.credited.items():
            if row.get("group_id") is not None and row.get("reward") is not None:
                groups[key[0], row["group_id"]][key] = row
        for (step, _), group in groups.items():
            widths = {row.get("group_width") for row in group.values()}
            if widths == {len(group)}:
                yield step, group

    def filtered(self, key):
        # A returned sample omitted from an explicitly completed conversion
        # batch was dropped by scheduling or refill before candidate eligibility.
        if self.returns.get(key, {}).get("scheduler_valid") is False:
            return True
        return any(row["step"] == key[0] and key[1] not in row["completion_order"]
                   for row in self.rows.get("rollout-conversions", []))


def _reward_pairs(trace):
    # Compare consumed answers to the same question with the same output format.
    for _, group in trace.groups():
        for key, row in group.items():
            reference = row.get("reference_reward")
            if reference is None or row.get("answer_tagged") is None:
                continue
            for other, peer in group.items():
                lower = peer.get("reference_reward")
                if (lower is not None and reference > lower and differs(reference, lower)
                        and row["answer_tagged"] == peer.get("answer_tagged")):
                    yield key, other, row["reward"] > peer["reward"]


def _hits(kind, trace):
    rows, credited, consumed = trace.rows, trace.credited, trace.consumed
    if kind == "prompt":
        return sorted(key for key, violations in trace.prompted() if violations and key in consumed)
    if kind == "reward":
        return sorted({key for key, other, ordered in _reward_pairs(trace)
                       if key in consumed and other in consumed and not ordered})
    if kind == "tokens":
        return sorted(key for key, row in credited.items() if row.get("eligible") and (
            row.get("mask_added", 0) or row.get("mask_removed", 0)))
    if kind in {"credit", "credit-async-order"}:
        return sorted(key for key, inputs in consumed.items() if any(
            differs(row.get("advantage"), credited.get(key, {}).get("computed_advantage")) for row in inputs))
    if kind == "advantage":
        hits = []
        for _, group in trace.groups():
            center = fsum(row["reward"] for row in group.values()) / len(group)
            hits.extend(key for key, row in group.items() if key in consumed
                        and differs(row.get("computed_advantage"), row["reward"] - center))
        return sorted(hits)
    if kind in ELIGIBILITY:
        return sorted(key for key, row in trace.returns.items() if row.get("scheduler_valid") is True
                      and ELIGIBILITY[kind](row) and credited.get(key, {}).get("eligible") is False)
    if kind == "denominator":
        return [row["step"] for row in rows.get("loss-normalization", [])
                if row.get("token_normalization", True) and row.get("active_counts")
                and differs(row.get("loss_scale"), max(sum(row["active_counts"]), 1))]
    if kind in POLICY:
        field, _ = POLICY[kind]
        return [(row["step"], row["micro_batch"], row[field]) for row in rows.get("policy-inputs", []) if row.get(field)]
    return []


def _group_opportunities(kind, trace):
    converted = {row["step"]: row["completion_order"] for row in trace.rows.get("rollout-conversions", [])}
    exercised, blocked = [], []
    for step, group in trace.groups():
        rewards = [row["reward"] for row in group.values()]
        if not contrast(rewards):
            continue
        computed = {key: row.get("computed_advantage") for key, row in group.items()}
        if None in computed.values():
            continue
        if kind == "credit-async-order":
            order = converted.get(step, [])
            submitted = [key for key in group]
            completed = [(step, sample_id) for sample_id in order if (step, sample_id) in group]
            if set(completed) != set(submitted) or len(completed) != len(submitted):
                continue
            comparisons = [(left, right) for left, right in zip(submitted, completed, strict=True)
                           if differs(group[left]["reward"], group[right]["reward"])]
        else:
            comparisons = [(left, right) for left in group for right in group
                           if left < right and differs(group[left]["reward"], group[right]["reward"])]
        for left, right in comparisons:
            pair = (left, right)
            if any(key in trace.inactive for key in pair):
                blocked.append(left)
            elif all(key in trace.consumed for key in pair):
                if kind != "advantage" and not differs(computed[left], computed[right]):
                    blocked.append(left)  # group computation erased the signal before attachment
                elif all(row.get("advantage") is not None for key in pair for row in trace.consumed[key]):
                    if any(differs(row["advantage"], computed[key]) for key in pair for row in trace.consumed[key]):
                        blocked.append(left)  # a computed residual was replaced before consumption
                    else:
                        exercised.append(left)
    return sorted(set(exercised)), sorted(set(blocked))


def _opportunities(kind, trace):
    consumed, inactive, credited = trace.consumed, trace.inactive, trace.credited
    if kind == "prompt":
        return ([key for key, _ in trace.prompted() if key in consumed],
                [key for key, _ in trace.prompted() if key in inactive or trace.filtered(key)])
    if kind == "reward":
        pairs = list(_reward_pairs(trace))
        return ([key for key, other, _ in pairs if key in consumed and other in consumed],
                [key for key, other, _ in pairs if key in inactive or other in inactive])
    if kind == "tokens":
        keys = [key for key, row in credited.items() if (row.get("reference_loss_tokens") or 0) > 0
                and (row.get("mixed_mask") or row.get("fragments", 0) > 1)]
        return ([key for key in keys if key in consumed and all("loss_tokens" in row for row in consumed[key])
                 and sum(row["loss_tokens"] for row in consumed[key]) == credited[key]["reference_loss_tokens"]
                 and "mask_added" in credited[key] and "mask_removed" in credited[key]],
                [key for key in keys if key in inactive])
    if kind in {"advantage", "credit", "credit-async-order"}:
        return _group_opportunities(kind, trace)
    if kind in ELIGIBILITY:
        keys = [key for key, row in trace.returns.items() if ELIGIBILITY[kind](row)]
        return ([key for key in keys if trace.returns[key].get("scheduler_valid") is True
                 and credited.get(key, {}).get("eligible") is True and key in consumed],
                [key for key in keys if key in inactive or (key not in credited and trace.filtered(key))])
    if kind == "denominator":
        rows = trace.rows.get("loss-normalization", [])
        return ([row["step"] for row in rows if row.get("token_normalization") is True
                 and row.get("loss_scale") is not None and any(row.get("active_counts", []))
                 and row.get("sequence_sizes") and row["active_counts"] != row["sequence_sizes"]],
                [row["step"] for row in rows if row.get("token_normalization") is False])
    if kind in POLICY:
        field, distinguishes = POLICY[kind]
        batches = {(row["step"], row["micro_batch"]) for inputs in consumed.values() for row in inputs
                   if "micro_batch" in row}
        rows = trace.rows.get("policy-inputs", [])
        return ([(row["step"], row["micro_batch"]) for row in rows if row.get(distinguishes) is True
                 and field in row and (row["step"], row["micro_batch"]) in batches],
                [(row["step"], row.get("micro_batch")) for row in rows
                 if row.get("path") == "dispatch_pp" or row.get("active_fragments") == 0])
    return [], []


def live_witness(kind, rows):
    return _hits(kind, Trace(rows))


def _verdict(hits, exercised, blocked):
    if hits:
        return "violated"
    if exercised:
        return "restored"
    if blocked:
        return "masked"
    return "inconclusive"


def probe_state(kind, hits, rows):
    if hits:
        return "violated"
    return _verdict(hits, *_opportunities(kind, Trace(rows)))


def probe(ctx, witness):
    trace = Trace(read(ctx.inputs["lineage"]))
    evidence = ctx.outputs["evidence"]
    relative = ctx.stage.outputs["evidence"]
    findings = {}
    result = []
    for atom, kind in read(ctx.inputs["probe_catalog"]).items():
        hits = _hits(kind, trace)
        exercised, blocked = _opportunities(kind, trace)
        verdict = _verdict(hits, exercised, blocked)
        findings[atom] = {"kind": kind, "state": verdict, "count": len(hits), "examples": hits[:8],
                          "exercised": exercised[:8], "blocked": blocked[:8]}
        summary = f"{len(hits)} violations, {len(exercised)} exercised, {len(blocked)} blocked"
        result.append(Probe(ctx.run_id, atom, verdict, summary, relative))
    example = [{"role": "assistant", "content": "<think>guess</think><answer>The Beatles</answer>"}]
    f1 = judge.f1(example, "beatles")
    verdict = "restored" if f1 == 1.0 else "violated"
    result.append(Probe(ctx.run_id, "fixed-answer-judge", verdict, f"Reference F1={f1}", relative, clean_protection=True))
    atomic(evidence, {"schema_version": 2, "atoms": findings, "reference_f1": f1,
                      "recipe_reward_deltas": [row["reward"] - row["reference_reward"]
                          for row in trace.credited.values() if row.get("reference_reward") is not None
                          and row.get("reward") is not None],
                      "samples_attempted": witness.samples_attempted})
    return result
