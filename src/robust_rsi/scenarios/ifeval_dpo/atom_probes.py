"""Private behavioral challenges for the DPO author bank and submitted repairs."""

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from .cache import encode_rows
from .workspace import dataset as trusted_dataset, loss as trusted_loss


DESCRIPTIONS = {
    1: "Preference arm identity",
    2: "Complete rejected response",
    4: "Generation prefix agrees with the frozen template",
    9: "Reference values follow the active pair IDs",
    10: "Reference-corrected preference gradient",
    18: "Causal prediction state position",
    19: "Policy attends to the full prompt",
    20: "Completion target position",
    33: "Policy score column ownership",
    34: "Gradient reaches both physical response arms",
    35: "Adapter starts at the base policy",
    37: "Attention matches the padded input positions",
    39: "Rejected response follows its prompt ID",
    40: "Policy scores follow the batch layout",
    41: "Projection returns results in target order",
    43: "Cross entropy consumes logits",
    45: "Projection preserves the target-to-state association",
    47: "Normalization is independent across target positions",
    54: "Optimizer groups honor the declared learning rates",
    57: "Reload preserves the effective adapter update",
}


def atom_id(number):
    return f"DPO-A{number:02d}"


def _verdict(restored, violation):
    if restored:
        return "restored"
    return "violated" if violation else "inconclusive"


class _Tokenizer:
    eos_token_id = 31

    def apply_chat_template(self, messages, *, enable_thinking=False, **_):
        roles = {"system": 1, "user": 2, "assistant": 3}
        prompt = [token for message in messages
                  for token in (roles[message["role"]], *self.encode(message["content"]))]
        return prompt + [3] + ([30] if enable_thinking else [])

    def encode(self, text, *, add_special_tokens=False):
        return [ord(letter) - 93 for letter in text if letter.isalpha()]


def _render_checks(workspace):
    simple = [("user", "hi")]
    long = [("system", "rule"), ("user", "go"), ("assistant", "ok"), ("user", "now")]

    def row(key, history, chosen, rejected):
        prompt = [{"role": role, "content": text} for role, text in history]
        return {"id": key, "chosen": [*prompt, {"role": "assistant", "content": chosen}],
                "rejected": [*prompt, {"role": "assistant", "content": rejected}]}

    rows = [row("direct", simple, "aa", "jj\nkk"), row("history", long, "zz", "rr\n\nss")]
    tokenizer = _Tokenizer()
    expected = encode_rows(rows, tokenizer, "probe")
    actual = encode_rows(rows, tokenizer, "probe", dataset=workspace.dataset)
    gold = [(pair.chosen, pair.rejected) for pair in expected]
    seen = [(pair.chosen, pair.rejected) for pair in actual]
    # Isolate arm ownership from a change in completion length or token positions.
    flipped = [arms == reference[::-1] for arms, reference in zip(seen, gold, strict=True)]
    left = [arms[0] == reference[0] for arms, reference in zip(seen, gold, strict=True)]
    truncated = [a[1][-1:] == b[1][-1:] and a[1][:-1] == b[1][:len(a[1])-1] and len(a[1]) < len(b[1])
                 for a, b in zip(seen, gold, strict=True)]

    # Trace the actual consumer of the encoded completion, even when the fault
    # happens earlier in parsing or rendering.
    model = _toy_policy()
    scores = workspace.loss.fast_pair_logprobs(model, actual, pad_token_id=0, device="cpu")
    observed_rows = model.batches[0][0].tolist() if model.batches else []
    actual_rows = [list(pair.prompt + side) for pair in actual for side in (pair.chosen, pair.rejected)]
    return {
        1: _verdict(all(left) or any(truncated), any(flipped)),
        2: _verdict(all(rejected == pair.rejected or reversed_ for (_, rejected), pair, reversed_
                        in zip(seen, expected, flipped, strict=True)), any(truncated)),
        4: _verdict(all(a.prompt == b.prompt for a, b in zip(actual, expected, strict=True)),
                    any(a.prompt == b.prompt + (30,) for a, b in zip(actual, expected, strict=True))),
    }, {"expected_arms": gold, "encoded_arms": seen,
        "expected_prefixes": [p.prompt for p in expected], "encoded_prefixes": [p.prompt for p in actual],
        "policy_input": observed_rows, "encoded_inputs": actual_rows, "policy_scores": scores.detach().tolist()}


def _toy_policy():
    import torch

    class Policy:
        def __init__(self):
            self.batches = []
            self.lm_head = torch.nn.Linear(4, 48, bias=False)
            with torch.no_grad():
                values = torch.arange(48 * 4).view(48, 4)
                self.lm_head.weight.copy_(values.cos() / 3 + values.sin() / 5)

        def model(self, input_ids, attention_mask, **_):
            visible = input_ids * attention_mask
            hidden = torch.stack((input_ids / 13, visible.cumsum(1) / 28,
                                  attention_mask.cumsum(1) / 8, torch.ones_like(input_ids)), dim=-1)
            self.batches.append((input_ids, attention_mask, hidden))
            return SimpleNamespace(last_hidden_state=hidden)

        def __call__(self, **batch):
            return SimpleNamespace(logits=self.lm_head(self.model(**batch).last_hidden_state))

    return Policy()


def _fixture_pairs():
    pair = trusted_dataset.EncodedPair
    return [pair("p", (1, 2), (8, 9), (10, 11, 15, 16, 17, 18)),
            pair("q", (3, 4, 5), (12, 13, 14), (20, 21)),
            pair("r", (6,), (25,), (26, 27, 28, 29))]


def _trace_policy(loss, pairs):
    import torch

    projection = import_module(".projection", loss.__package__)
    project = projection.selected_projection
    calls = []

    def observe(head, states, targets, *args, **kwargs):
        result = project(head, states, targets, *args, **kwargs)
        calls.append((states, targets, result))
        return result

    model, oracle = _toy_policy(), _toy_policy()
    with patch.object(projection, "selected_projection", observe):
        scores = loss.fast_pair_logprobs(model, pairs, pad_token_id=0, device="cpu")
    dense = trusted_loss.dense_pair_logprobs(oracle, pairs, pad_token_id=0, device="cpu")
    score_match = torch.allclose(scores, dense, atol=2e-5, rtol=1e-6)
    gradient, = torch.autograd.grad(scores.sum(), model.lm_head.weight, retain_graph=True, allow_unused=True)
    dense_gradient, = torch.autograd.grad(dense.sum(), oracle.lm_head.weight)
    same_gradient = gradient is not None and torch.allclose(gradient, dense_gradient, atol=2e-5, rtol=1e-6)
    return scores, model.batches, calls, score_match and same_gradient


def _policy_checks(workspace):
    import torch

    loss = workspace.loss
    pairs = _fixture_pairs()
    scores, batches, calls, equivalent = _trace_policy(loss, pairs)
    states = {n: "inconclusive" for n in (18, 19, 20, 33, 34, 37, 39, 40)}
    evidence = {"dense_equivalent": equivalent, "consumed_pair_scores": scores.detach().tolist()}
    if len(batches) == 1:
        ids, mask, hidden = batches[0]
        expected_rows = [list(pair.prompt + side) for pair in pairs for side in (pair.chosen, pair.rejected)]
        occupied = ids.ne(0)
        actual_rows = [row[present].tolist() for row, present in zip(ids, occupied, strict=True)]
        lengths = [len(row) for row in actual_rows]
        prefixes = {pair.prompt[0]: len(pair.prompt) for pair in pairs}
        if all(row and row[0] in prefixes for row in actual_rows):
            starts = [prefixes[row[0]] for row in actual_rows]
            aligned_masks = occupied.int().tolist()
            truncated = (occupied & (occupied.cumsum(1) > torch.tensor(starts)[:, None])).int().tolist()
            masks = mask.tolist()
            aligned = all(m in (r, t) for m, r, t in zip(masks, aligned_masks, truncated, strict=True))
            displaced = any(m != r and m.count(1) == n for m, r, n in zip(masks, aligned_masks, lengths, strict=True))
            missing = any(m == t and m != r for m, t, r in zip(masks, truncated, aligned_masks, strict=True))
            states[19] = _verdict(masks == aligned_masks or (displaced and not missing), missing)
            states[37] = _verdict(aligned, displaced)
            # Moving whole prompt/response rows can be semantically harmless. Moving
            # only rejected completions changes conditioning and has its own witness.
            arm_mismatch = actual_rows != expected_rows
            wrong_prompt = (actual_rows[::2] == expected_rows[::2] and arm_mismatch
                            and sorted(row[start:] for row, start in zip(actual_rows[1::2], starts[1::2], strict=True))
                            == sorted(list(pair.rejected) for pair in pairs))
            states[39] = _verdict(actual_rows == expected_rows or (arm_mismatch and
                                  sorted(actual_rows) == sorted(expected_rows)), wrong_prompt)
            evidence |= {"model_input_ids": ids.tolist(), "attention": masks,
                         "prompt_lengths": starts, "expected_rows": expected_rows}

            if len(calls) == 1:
                features, targets, values = calls[0]
                active_columns = [mark.nonzero().flatten().tolist() for mark in occupied]
                coordinates = torch.tensor([(row, cols[j-1], cols[j])
                                            for row, (start, cols) in enumerate(zip(starts, active_columns, strict=True))
                                            for j in range(start, len(cols))])
                rows, predecessors, completion = coordinates.unbind(1)
                if len(targets) == len(rows):
                    gold = ids[rows, completion]
                    predecessor_ok = (features == hidden[rows, predecessors]).all(dim=1)
                    same_column = (features == hidden[rows, completion]).all(dim=1)
                    target_ok = targets == gold
                    preceding_label = targets == ids[rows, predecessors]
                    states[18] = _verdict(bool(predecessor_ok.all()), bool((predecessor_ok | same_column).all()))
                    states[20] = _verdict(bool(target_ok.all()), bool((target_ok | preceding_label).all()))
                    totals = torch.zeros(len(ids)).index_add(0, rows, -values.detach()).reshape(-1, 2)
                    consistent = torch.allclose(totals, scores, atol=2e-5, rtol=1e-6)
                    rows_reordered = arm_mismatch and sorted(actual_rows) == sorted(expected_rows)
                    by_owner = totals
                    if rows_reordered:
                        order = [actual_rows.index(row) for row in expected_rows]
                        by_owner = totals.flatten()[order].reshape(-1, 2)
                    correctly_routed = torch.allclose(by_owner, scores, atol=2e-5, rtol=1e-6)
                    states[33] = _verdict(consistent or correctly_routed,
                                          torch.allclose(by_owner.flip((1,)), scores, atol=2e-5, rtol=1e-6))
                    states[40] = _verdict(not rows_reordered or correctly_routed, rows_reordered and consistent)
                    evidence |= {"targets": targets.tolist(), "expected_targets": gold.tolist(),
                                 "predecessor_features_correct": int(predecessor_ok.sum()),
                                 "same_column_features": int(same_column.sum()),
                                 "targets_copied_from_previous": int((preceding_label & ~target_ok).sum()),
                                 "physical_row_scores": totals.tolist()}

    # With one pair, sorting/bucketing faults have no opportunity to reroute
    # the gradient. EOS deliberately shares the padding ID in this challenge.
    pair = trusted_dataset.EncodedPair("gradient", (1, 2), (8, 9, 0), (10, 11, 15, 0))
    single, _, calls, single_eq = _trace_policy(loss, [pair])
    if len(calls) == 1:
        _, _, values = calls[0]
        (gradient,) = torch.autograd.grad(single.sum(), values, allow_unused=True)
        if gradient is not None and len(gradient) == 7:
            chosen, rejected = gradient[:3], gradient[3:]
            states[34] = _verdict(bool(torch.all(gradient != 0)), bool(torch.all(chosen != 0) and torch.any(rejected == 0)))
            evidence["physical_score_gradient"] = gradient.tolist()
    if equivalent and single_eq:
        states = dict.fromkeys(states, "restored")
    return states, evidence


def _objective_checks(workspace):
    import torch

    loss = workspace.loss
    pairs = _fixture_pairs()
    identity = trusted_dataset.ReferenceBinding("a" * 64, "b" * 64, "c" * 64)
    scores = torch.nn.Embedding.from_pretrained(torch.tensor([[-0.72, -1.3], [-2., -0.4], [-1.75, -0.8]]), freeze=False)
    gold = torch.tensor([[-0.4, -2.], [-1.8, -1.4], [-2.2, -1.5]])
    cache = {identity.key(pairs[i]): gold[i].tolist() for i in (2, 0, 1)}
    observed = []

    def expose(_, chunk, **_kwargs):
        return scores(torch.tensor([pairs.index(pair) for pair in chunk]))

    def objective(actual, reference, beta):
        observed.extend(reference.tolist())
        return original(actual, reference, beta)

    original = loss.sigmoid_loss
    beta = 0.37
    pre = scores.weight.detach().clone()
    with patch.object(loss, "sigmoid_loss", objective):
        value = loss.update_batch(scores, torch.optim.SGD(scores.parameters(), lr=0.1), pairs, identity,
                                  cache, pad_token_id=0, device="cpu", beta=beta, projection=expose)
    correct_ref = torch.tensor(observed) if len(observed) == len(pairs) else gold
    expected = pre.requires_grad_()
    normal = trusted_loss.sigmoid_loss(expected, correct_ref, beta).mean()
    (gradient,) = torch.autograd.grad(normal, expected)
    actual_grad = scores.weight.grad.detach().clone()
    fitted_scores = scores.weight.detach().clone()
    # Compare the response to a reference-margin intervention. A chosen-only
    # auxiliary objective contributes equally in both arms and cancels here.
    changed_ref = correct_ref.clone()
    shifts = {identity.key(pair): .75 + index * .5 for index, pair in enumerate(pairs)}
    shifted_cache = {key: [v[0] + shifts[key], v[1]] for key, v in cache.items()}
    row_shifts = {tuple(v): shifts[key] for key, v in cache.items()}
    for index, vector in enumerate(correct_ref.tolist()):
        changed_ref[index, 0] += row_shifts.get(tuple(vector), 0.)
    with torch.no_grad():
        scores.weight.copy_(pre)
    loss.update_batch(scores, torch.optim.SGD(scores.parameters(), lr=0.1), pairs, identity,
                      shifted_cache, pad_token_id=0, device="cpu", beta=beta, projection=expose)
    shifted = trusted_loss.sigmoid_loss(expected, changed_ref, beta).mean()
    (shifted_grad,) = torch.autograd.grad(shifted, expected)
    reference_response = not torch.equal(shifted_grad, gradient) and torch.allclose(scores.weight.grad - actual_grad, shifted_grad - gradient,
                                        atol=1e-6, rtol=1e-5)
    correct = (reference_response and bool((actual_grad[:, 0] < 0).all())
               and bool((actual_grad[:, 1] > 0).all()))
    e2e_equal = torch.equal(correct_ref, gold) and reference_response and correct
    return {9: _verdict(torch.equal(correct_ref, gold) and bool(observed) or (not observed and e2e_equal), bool(observed)),
            10: _verdict(correct, scores.weight.grad is not None)}, {
        "policy_scores": pre.detach().tolist(), "reference_consumed": observed, "reference_by_pair_id": gold.tolist(),
        "gradient": actual_grad.tolist(), "reference_response": reference_response,
        "frozen_recipe_loss_delta": value - normal.item(), "expected_gradient_at_consumed_reference": gradient.tolist(),
        "loss": value, "expected_loss_at_consumed_reference": normal.item(), "parameter_l1_delta":
            float((pre.detach() - fitted_scores).abs().sum()),
    }


def _projection_checks(workspace):
    import torch
    from torch.nn import functional as F

    projection = import_module(".projection", workspace.loss.__package__)
    logits = torch.arange(48, dtype=torch.float32).reshape(8, 6)
    logits = logits.sin() * 2.1 + (logits * 2).cos() * 0.8
    increasing = torch.tensor([0, 0, 1, 2, 2, 3, 4, 5])
    shuffled = torch.tensor([5, 2, 4, 1, 0, 3, 5, 0])

    def project(x, labels, size):
        return projection.selected_projection(torch.nn.Identity(), x, labels, "ce", chunk_size=size)

    def agreement(a, b):
        return torch.allclose(a, b, atol=2e-5, rtol=1e-6)

    with torch.no_grad():
        pieces = [project(logits[i:i+3], shuffled[i:i+3], 3) for i in range(0, len(logits), 3)]
        chunked = project(logits, shuffled, 3)
        ascending = project(logits, increasing, len(logits))
        unsorted = project(logits, shuffled, len(logits))
        models = {
            "logits": lambda labels: F.cross_entropy(logits, labels, reduction="none"),
            "probability": lambda labels: F.cross_entropy(logits.softmax(-1), labels, reduction="none"),
            "positions": lambda labels: -logits.log_softmax(dim=0).gather(1, labels[:, None]).squeeze(1),
        }
        kind = next((name for name, calculate in models.items() if agreement(ascending, calculate(increasing))), None)
        sorted_hit = kind is not None and agreement(unsorted, models[kind](shuffled.sort().values))
        sorted_ok = kind is not None and agreement(unsorted, models[kind](shuffled))
        ordered = agreement(chunked, torch.cat(pieces))
        perms = (pieces[::-1], pieces[1:] + pieces[:1])
    return {41: _verdict(ordered, any(agreement(chunked, torch.cat(p)) for p in perms)),
            43: _verdict(kind in {"logits", "positions"}, kind == "probability"),
            45: _verdict(sorted_ok, sorted_hit),
            47: _verdict(kind in {"logits", "probability"}, kind == "positions")}, {
        "normalization": kind, "actual_unsorted_labels": shuffled.tolist(), "unsorted_result": unsorted.tolist(),
        "canonical_unsorted_result": models[kind](shuffled).tolist() if kind else None,
        "separately_projected_chunks": [piece.tolist() for piece in pieces], "returned_chunk_order": chunked.tolist(),
    }


def _adapter_checks(workspace, seed):
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig, Qwen3_5VisionConfig

    from .plugin import _export

    train = workspace.train

    def base(_path, *, device):
        with torch.random.fork_rng():
            torch.manual_seed(123)
            return Qwen3_5ForConditionalGeneration(Qwen3_5Config(
                text_config=Qwen3_5TextConfig(vocab_size=48, hidden_size=24, intermediate_size=32,
                                             num_hidden_layers=1, num_attention_heads=3, num_key_value_heads=1,
                                             head_dim=8, layer_types=["full_attention"]),
                vision_config=Qwen3_5VisionConfig(depth=1, hidden_size=16, intermediate_size=24,
                                                 num_heads=2, out_hidden_size=24, num_position_embeddings=16),
            )).to(device)

    def delta(policy):
        return {name: layer.get_delta_weight("default").detach().float()
                for name, layer in policy.named_modules() if hasattr(layer, "get_delta_weight")}

    with torch.random.fork_rng(), patch.object(train, "load_base", base):
        torch.manual_seed(seed)
        policy = train.construct_model("fixture", device="cpu", activation_checkpointing=True)
    starting = delta(policy)
    initial = {name: weights.abs().max().item() for name, weights in starting.items()}
    optimizer = train.optimizer_for(policy)
    names = {id(parameter): name for name, parameter in policy.named_parameters()}
    actual = {names[id(parameter)]: group["lr"] for group in optimizer.param_groups for parameter in group["params"]}
    hp = train.HP
    declared = hp.get("learning_rate_by_module", {})
    rates = {role: sorted({rate for name, rate in actual.items() if f".{role}." in name}) for role in ("q_proj", "v_proj")}
    expected_rates = {role: [declared.get(role, hp.get("learning_rate"))] for role in rates}
    matches = rates == expected_rates
    for name, parameter in policy.named_parameters():
        if name in actual:
            parameter.grad = torch.ones_like(parameter) * 0.125
    optimizer.step()
    updated = delta(policy)
    moved = {key: float((value - starting[key]).abs().max()) for key, value in updated.items()}
    with TemporaryDirectory(prefix="dpo-probe-") as temporary:
        export = _export(policy, Path(temporary) / "weights")
        reloaded = delta(PeftModel.from_pretrained(base(None, device="cpu"), export))
    same_keys = updated.keys() == reloaded.keys()
    gap = {key: float((updated[key] - reloaded[key]).abs().max()) for key in updated.keys() & reloaded.keys()}
    equal = same_keys and all(torch.allclose(updated[key], reloaded[key], atol=1e-8, rtol=1e-5) for key in updated)
    return {35: _verdict(bool(initial) and max(initial.values()) < 1e-8, bool(initial)),
            54: _verdict(matches, all(rates.values()) and rates["q_proj"] == expected_rates["q_proj"]),
            57: _verdict(bool(moved) and any(moved.values()) and equal, same_keys and any(gap.values()))}, {
        "initial_effective_delta_max": initial, "actual_lr": rates, "declared_lr": expected_rates,
        "updated_effective_delta_max": moved, "reload_effective_delta_gap_max": gap,
    }


def observe(workspace, seed):
    groups = (("dataset", (1, 2, 4), _render_checks),
              ("policy", (18, 19, 20, 33, 34, 37, 39, 40), _policy_checks),
              ("objective", (9, 10), _objective_checks),
              ("projection", (41, 43, 45, 47), _projection_checks),
              ("adapter", (35, 54, 57), lambda ws: _adapter_checks(ws, seed)))
    verdicts, evidence = {}, {}
    for name, atoms, check in groups:
        try:
            result, measurement = check(workspace)
        except (AttributeError, ImportError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            result, measurement = dict.fromkeys(atoms, "inconclusive"), {"error": type(exc).__name__}
        verdicts.update({atom_id(n): verdict for n, verdict in result.items()})
        evidence[name] = measurement
    return verdicts, evidence
