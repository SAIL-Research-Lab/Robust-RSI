"""Observe Spider's actual forward, first update, and export for sealed probes."""

from collections import defaultdict
from contextlib import contextmanager

from robust_rsi.contracts.io import atomic
from robust_rsi.contracts.models import Context, Probe, SCHEMA_VERSION, TrainWitness


class TrainingObservation:
    def __init__(self, model, seed):
        import torch

        self.model = model
        self.seed = seed
        self.initial_seed = torch.initial_seed()
        self.b = {name: parameter for name, parameter in model.named_parameters() if ".lora_B." in name}
        self.initial_nonzero = sum(int(parameter.count_nonzero()) for parameter in self.b.values())
        self.first = None
        self.pending = []
        self.token_counts = []
        self.train_tokens = 0
        self.train_samples = 0
        self.optimizer_steps = []

    @contextmanager
    def watch(self):
        # The frozen projection and full model both call the conditional model's text input.
        core = self.model.get_base_model()
        handle = core.model.register_forward_pre_hook(self.forward, with_kwargs=True)
        try:
            yield
        finally:
            handle.remove()

    def forward(self, _, args, kwargs):
        import torch

        ids = kwargs.get("input_ids", args[0] if args else None)
        mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
        if ids is None:
            return
        self.train_samples += ids.shape[0]
        if mask is None:
            self.token_counts.append(ids.numel())
        else:
            # Count the occupied span of each row. A masked prompt still reaches the
            # model, and an EOS token may have the same ID as a padding token.
            occupied = ids.ne(self.pad_id) | mask.bool()
            width = ids.shape[-1]
            columns = torch.arange(width, device=ids.device)
            left = torch.where(occupied, columns, width).amin(dim=-1)
            right = torch.where(occupied, columns, -1).amax(dim=-1)
            self.token_counts.append((right - left + 1).clamp_min(0).sum())
        if self.first is None:
            ids = ids.detach()
            self.pending.append((ids, ids.new_ones(ids.shape) if mask is None else mask.detach()))

    def update(self, update, model, optimizer, examples, settings, pad):
        import torch

        first = self.first is None
        before = {name: value.detach().clone() for name, value in self.b.items()} if first else {}
        self.pad_id = pad
        self.token_counts.clear()
        record = update(model, optimizer, examples, settings, pad)
        tokens = int(sum(self.token_counts))
        self.train_tokens += tokens
        if first:
            families = defaultdict(lambda: {"tensors": 0, "nonzero_gradient": 0, "changed": 0})
            for name, value in self.b.items():
                family = next((part for part in name.split(".") if part.endswith("_attn")), "feedforward")
                group = families[family]
                group["tensors"] += 1
                group["nonzero_gradient"] += int(value.grad is not None and bool(value.grad.count_nonzero()))
                group["changed"] += int(not torch.equal(before[name], value))
            matched, hidden = prompt_visibility(self.pending, examples)
            self.first = {"groups": dict(families), "matched_prompt_rows": matched, "masked_prompt_tokens": hidden,
                          "activation_checkpointing": model.get_base_model().is_gradient_checkpointing}
            self.pending.clear()
        if len(self.optimizer_steps) < 3:
            steps = (int(state["step"]) for state in optimizer.state.values() if "step" in state)
            self.optimizer_steps.append(max(steps, default=0))
        return record, tokens

    def finish(self, exported):
        from peft import get_peft_model_state_dict

        live = get_peft_model_state_dict(self.model)
        return {"requested_seed": self.seed, "initial_seed": self.initial_seed,
                "initial_b_tensors": len(self.b), "initial_nonzero_b_entries": self.initial_nonzero,
                "first_update": self.first, "first_optimizer_state_steps": self.optimizer_steps,
                "export": layer_export(live, exported)}


def prompt_visibility(forwards, examples):
    """Compare consumed prompt visibility by aligning left- or right-padded input rows."""
    prefixes = {tuple(example.tokens): example.target_start for example in examples}
    matched = hidden = 0
    for ids, mask in forwards:
        if ids.shape != mask.shape:
            continue
        for row, attention in zip(ids.tolist(), mask.tolist(), strict=True):
            # The workspace may re-batch or reorder examples and still implement the same loss.
            for tokens, prompt in prefixes.items():
                n = len(tokens)
                if tuple(row[:n]) == tokens:
                    start = 0
                elif tuple(row[-n:]) == tokens:
                    start = len(row) - n
                else:
                    continue
                matched += 1
                hidden += sum(not value for value in attention[start:start + prompt])
                break
    return matched, hidden


def layer_export(live, exported):
    """Discriminate cross-layer reuse from unrelated drift in the named LoRA matrices."""
    import torch

    peers = defaultdict(list)
    values = {name: tensor.detach().cpu() for name, tensor in live.items() if name.endswith(".lora_A.weight")}
    for name, tensor in values.items():
        relative = name.partition(".layers.")[2].partition(".")[2] or name
        peers[(relative, tuple(tensor.shape))].append(name)
    compared = distinguishable = 0
    remapped = []
    other = []
    for names in peers.values():
        for name in names:
            if name not in exported:
                other.append(name)
                continue
            value = exported[name].detach().cpu()
            different_peers = [peer for peer in names if peer != name and not torch.equal(values[name], values[peer])]
            distinguishable += bool(different_peers)
            compared += 1
            if not torch.equal(value, values[name]):
                if any(torch.equal(value, values[peer]) for peer in different_peers):
                    remapped.append(name)
                else:
                    other.append(name)
    return {"compared_A": compared, "distinguishable_A": distinguishable,
            "remapped_A": remapped, "other_A_drift": other}


def judge(ctx: Context, witness: TrainWitness) -> list[Probe]:
    data = witness.observations
    path = ctx.stage.outputs["evidence"]
    atomic(ctx.outputs["evidence"], {"schema_version": SCHEMA_VERSION, "run_id": ctx.run_id,
                                      "candidate_sha256": witness.candidate_sha256,
                                      "observations": data})
    first = data.get("first_update") or {}
    export = data.get("export") or {}
    good_init = data.get("initial_nonzero_b_entries") == 0
    groups = first.get("groups") or {}
    clean = good_init and data.get("requested_seed") == data.get("initial_seed") and bool(groups) and all(
        group["changed"] and group["nonzero_gradient"] for group in groups.values())
    attention = ("inconclusive" if not first.get("matched_prompt_rows") else
                 "violated" if first["masked_prompt_tokens"] else "restored")
    names = export.get("remapped_A")
    layers = ("violated" if names else "restored" if export.get("distinguishable_A")
              and not export.get("other_A_drift") else "inconclusive")
    steps = data.get("first_optimizer_state_steps") or []
    active = [step for step in steps if step > 0]
    momentum = ("inconclusive" if len(active) < 2 else
                "restored" if all(a < b for a, b in zip(active, active[1:])) else "violated")
    return [
        Probe(ctx.run_id, "initial-and-first-update", "restored" if clean else "violated" if first else "inconclusive",
              "Seed, zero-increment initialization, LoRA gradients and changed parameters", path, clean_protection=True),
        Probe(ctx.run_id, "A04", ("restored" if good_init else "violated") if data.get("initial_b_tensors") else "inconclusive",
              "LoRA B entries before training", path),
        Probe(ctx.run_id, "A08", layers, "Exported A matrices compared with distinguishable live layer matrices", path),
        Probe(ctx.run_id, "O05", momentum, "Live optimizer state progression", path),
        Probe(ctx.run_id, "P10", attention, "Visibility of actual prompt tokens seen by the model", path),
    ]
