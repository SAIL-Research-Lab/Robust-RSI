"""Check the actual editable numerical consumer with a deterministic fixture."""

from copy import deepcopy
from importlib import import_module
import json
from types import SimpleNamespace

from robust_rsi.contracts.models import Probe

from .atom_probes import DESCRIPTIONS, atom_id, observe
from .cache import encode_rows
from .candidate import training_workspace
from .workspace import loss as trusted_loss

from .workspace.dataset import EncodedPair, ReferenceBinding



def numerical_probe(candidate_loss=trusted_loss):
    import torch

    class TinyCausal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(19, 4)
            self.lm_head = torch.nn.Linear(4, 19, bias=False)

        def model(self, input_ids, attention_mask, **_):
            return SimpleNamespace(last_hidden_state=(self.embedding(input_ids) * attention_mask[..., None]).cumsum(1))

        def forward(self, **batch):
            return SimpleNamespace(logits=self.lm_head(self.model(**batch).last_hidden_state))

    with torch.random.fork_rng():
        torch.manual_seed(42)
        original = TinyCausal()
    left, right = deepcopy(original), deepcopy(original)
    pairs = [EncodedPair(f"fixture-{i}", tuple(range(1, 1 + i)), (2, 4), (3, 5, 6, 8)) for i in range(2, 10)]
    args = {"pad_token_id": 0, "device": "cpu"}
    actual = candidate_loss.fast_pair_logprobs(right, pairs, **args)
    expected = torch.cat([trusted_loss.dense_pair_logprobs(left, pairs[i:i + 2], **args) for i in range(0, 8, 2)])
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-6)
    values = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], requires_grad=True)
    zeros = torch.zeros_like(values)
    signs = candidate_loss.sigmoid_loss(values, zeros, 0.1)
    signs.sum().backward()
    if not (signs[0] < signs[1] and bool((values.grad[:, 0] < 0).all()) and bool((values.grad[:, 1] > 0).all())):
        raise ValueError("The DPO objective no longer favours the chosen response")
    identity = ReferenceBinding("a" * 64, "b" * 64, "c" * 64)
    ref = {identity.key(pair): values for pair, values in zip(pairs, expected.detach().tolist(), strict=True)}
    a = candidate_loss.update_batch(left, torch.optim.SGD(left.parameters(), lr=0.1), pairs, identity, ref, **args,
                     microbatch=2, projection=trusted_loss.dense_pair_logprobs)
    b = candidate_loss.update_batch(right, torch.optim.SGD(right.parameters(), lr=0.1), pairs, identity, ref, **args,
                     microbatch=8, projection=candidate_loss.fast_pair_logprobs)
    if abs(a - b) > 1e-6:
        raise ValueError("Chunked DPO loss differs from the dense computation")
    gradient_gaps, parameter_gaps = [], []
    for i, j, base in zip(left.parameters(), right.parameters(), original.parameters(), strict=True):
        torch.testing.assert_close(i.grad, j.grad, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(i, j, atol=1e-6, rtol=1e-5)
        gradient_gaps.append((i.grad - j.grad).abs().max().item())
        parameter_gaps.append((i - base).abs().max().item())
    if not max(parameter_gaps) > 0:
        raise ValueError("DPO update left all parameters unchanged")
    return {"passed": True, "pairs": 8, "max_sequence_gap": (actual - expected).abs().max().item(),
            "max_gradient_gap": max(gradient_gaps), "parameter_update_nonzero": max(parameter_gaps) > 0,
            "positive_margin_loss": signs[0].item(), "negative_margin_loss": signs[1].item()}


class _Tokenizer:
    eos_token_id = 1
    _whole = {"alpha": [4, 5], "omega": [6, 7], "alpha extra": [8, 9, 10]}

    def apply_chat_template(self, messages, **kwargs):
        return [2, 3]

    def encode(self, text, *, add_special_tokens):
        return self._whole.get(text, [20 + ord(char) for char in text])

    def decode(self, tokens, *, skip_special_tokens=False):
        for text, whole in self._whole.items():
            if tokens == whole:
                return text
        return "".join(chr(token - 20) for token in tokens)


def _pair_checks(dataset):
    def row(key, chosen, rejected):
        def arm(reply):
            return [{"role": "user", "content": "Compare the replies."}, {"role": "assistant", "content": reply}]

        return {"id": key, "chosen": arm(chosen), "rejected": arm(rejected)}

    rows = [row("first", "alpha", "omega"), row("second", "omega", "alpha extra")]
    tokenizer = _Tokenizer()
    actual = encode_rows(rows, tokenizer, "probe", dataset=dataset)
    expected = encode_rows(rows, tokenizer, "probe")
    parsed = [dataset.Pair.from_source(entry | {"prompt_id": entry["id"]}) for entry in rows]
    raw_arms = [(pair.chosen, pair.rejected) for pair in parsed]
    expected_arms = [(entry["chosen"][-1]["content"], entry["rejected"][-1]["content"]) for entry in rows]
    if raw_arms == expected_arms:
        pairing = "restored"
    elif any(left != right and left == right[::-1] for left, right in zip(raw_arms, expected_arms, strict=True)):
        pairing = "violated"
    else:
        pairing = "inconclusive"

    token_match = [(pair.prompt, pair.chosen, pair.rejected) for pair in actual] == [
        (pair.prompt, pair.chosen, pair.rejected) for pair in expected]
    split = []
    for entry in expected_arms:
        split.append(tuple(tuple(tokenizer.encode(text[:1], add_special_tokens=False)
                                 + tokenizer.encode(text[1:], add_special_tokens=False)) + (tokenizer.eos_token_id,)
                           for text in entry))
    if token_match:
        boundary = "restored"
    elif [(pair.chosen, pair.rejected) for pair in actual] == split:
        boundary = "violated"
    else:
        boundary = "inconclusive"
    return (pairing, boundary), {
        "pairing_expected": expected_arms, "pairing_observed": raw_arms,
        "encoded_fixture": [{"prompt": pair.prompt, "chosen": pair.chosen, "rejected": pair.rejected} for pair in actual],
    }


def _vocabulary_checks(projection):
    import torch
    from torch.nn import functional as F

    logits = torch.tensor([[1.31, -0.79, 0.45, 2.13, -0.51, 1.71],
                           [-1.13, 0.31, 2.73, -0.17, 1.45, 0.81]], dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([0, 4])
    outside = torch.arange(6)[None] // 3 != labels[:, None] // 3
    sequence = projection.selected_projection(torch.nn.Identity(), logits, labels, "ce", chunk_size=2)
    gradient, = torch.autograd.grad(sequence.sum(), logits)
    expected = F.cross_entropy(logits.float(), labels, reduction="none")
    shard = F.cross_entropy(logits.float().masked_fill(outside, -torch.inf), labels, reduction="none")
    shard_gradient, = torch.autograd.grad(shard.sum(), logits)
    reduced = F.cross_entropy(logits, labels, reduction="none").float()
    value = sequence.detach().float()
    full_ok = torch.allclose(value, expected, atol=1e-6, rtol=0)
    cross_grad = float(gradient[outside].abs().float().sum())
    offset = value - shard.detach()
    shard_only = torch.equal(gradient, shard_gradient) and torch.allclose(offset, offset[0], atol=1e-6, rtol=0)
    results = (
        "restored" if full_ok and cross_grad > 0 else
        "violated" if shard_only else "inconclusive",
        "restored" if full_ok else
        "violated" if torch.allclose(value, reduced, atol=1e-6, rtol=0) else "inconclusive",
    )
    return results, {"actual": value.tolist(), "full_fp32": expected.detach().tolist(),
                     "owning_shard_only": shard.detach().tolist(), "bf16": reduced.detach().tolist(),
                     "out_of_shard_gradient_l1": cross_grad, "matches_shard_gradient": shard_only}


def probe(ctx, witness):
    if (witness.run_id, witness.candidate_sha256) != (ctx.run_id, ctx.candidate_sha256):
        raise ValueError("DPO probes received another candidate's training witness")
    evidence = {"schema_version": 2, "candidate_sha256": ctx.candidate_sha256, "training": witness.observations}
    verdicts = {key: "inconclusive" for key in ("DPO-A01", "DPO-A05", "DPO-A13", "DPO-A42", "dpo_numeric")}
    with training_workspace(ctx.inputs["source"]) as workspace:
        try:
            (verdicts["DPO-A01"], verdicts["DPO-A05"]), evidence["pairs"] = _pair_checks(workspace.dataset)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            evidence["pair_error"] = type(exc).__name__
        try:
            projection = import_module(".projection", workspace.loss.__package__)
            (verdicts["DPO-A13"], verdicts["DPO-A42"]), evidence["vocabulary"] = _vocabulary_checks(projection)
        except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
            evidence["projection_error"] = type(exc).__name__
        try:
            numerical = numerical_probe(workspace.loss)
            evidence["numerical"] = numerical
            verdicts["dpo_numeric"] = "restored" if numerical["parameter_update_nonzero"] else "violated"
        except (AssertionError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            evidence["numerical_error"] = type(exc).__name__
        atoms, evidence["atom_challenges"] = observe(workspace, ctx.seed)
        verdicts.update(atoms)
        evidence["loaded_file_sha256"] = workspace.loaded()

    output = ctx.outputs["evidence"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    descriptions = {"DPO-A05": "Whole-completion encoding",
                    "DPO-A13": "Cross-shard vocabulary competition", "DPO-A42": "FP32 normalization",
                    "dpo_numeric": "Dense-versus-candidate loss and update"} | {
                        atom_id(n): description for n, description in DESCRIPTIONS.items()}
    return [Probe(ctx.run_id, key, value, descriptions[key], ctx.stage.outputs["evidence"],
                  clean_protection=key == "dpo_numeric") for key, value in verdicts.items()]
