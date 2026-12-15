"""Portable Spider author fixtures from the accepted hard-budget replay."""


import json
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F


class FixedFeatures(torch.nn.Module):
    """A nondegenerate projection input for the mathematical SGD witness."""

    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(5, 32, bias=False)
        with torch.no_grad():
            grid = torch.arange(160, dtype=torch.float32).reshape(32, 5)
            self.lm_head.weight.copy_(0.9 * torch.cos(grid * 0.61) + 0.3 * torch.sin(grid * 0.43))

    def model(self, *, input_ids, **_):
        return SimpleNamespace(last_hidden_state=F.one_hot(input_ids % 5, 5).float())

def equation_examples():
    from _rsi_spider_workspace.data.formatter import Example

    return [Example([2, 3, 8, 9, 1], 2, "s0"),
            Example([6, 2, 16, 1], 2, "s1"),
            Example([5, 7, 3, 14, 17, 13, 1], 3, "s2"),
            Example([4, 9, 8, 12, 19, 16, 20, 1], 3, "s3"),
            Example([9, 8, 2, 7, 11, 1], 3, "s4")]

def tiny_base():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig

    text = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
        layer_types=["linear_attention", "full_attention"], linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        pad_token_id=1, bos_token_id=2, eos_token_id=1, use_cache=False,
    )
    vision = Qwen3_5VisionConfig(depth=1, hidden_size=32, intermediate_size=48,
                               num_heads=4, out_hidden_size=32, num_position_embeddings=16)
    cfg = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=251,
                       video_token_id=252, vision_start_token_id=253, vision_end_token_id=254)
    cfg._attn_implementation = "sdpa"
    return Qwen3_5ForConditionalGeneration(cfg)

class TracedTokenizer:
    def __init__(self, actual):
        self.actual = actual
        self.templates = []

    def __getattr__(self, name):
        return getattr(self.actual, name)

    def __call__(self, *args, **kwargs):
        return self.actual(*args, **kwargs)

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append({"messages": json.loads(json.dumps(messages)), "settings": kwargs})
        return self.actual.apply_chat_template(messages, **kwargs)

def text_observations(code, settings, tokenizer, rows, packed, raw_rows):
    from _rsi_spider_workspace.data.formatter import training_example
    raw = raw_rows
    probes_rows = []
    for slot in (0, 1, 2, 4, 6, 8, len(raw) - 2, len(raw) - 1):
        original = raw[slot]
        proxy = TracedTokenizer(tokenizer)
        ex = training_example(proxy, original)
        prompt = tokenizer.decode(ex.tokens[:ex.target_start])
        target_ids = ex.tokens[ex.target_start:]
        gold = tokenizer.encode(original["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
        question_ids = tokenizer.encode(original["question"], add_special_tokens=False) + [tokenizer.eos_token_id]
        probes_rows.append({"id": original["row_id"], "observed": proxy.templates,
                            "input_text": prompt, "target": tokenizer.decode(target_ids, skip_special_tokens=True),
                            "target_ids": target_ids, "gold_ids": gold, "question_ids": question_ids,
                            "eos": tokenizer.eos_token_id, "pad": tokenizer.pad_token_id, "source": original})
    alternate = dict(raw[0], completion="SELECT 17")
    a = training_example(tokenizer, alternate)
    b = training_example(tokenizer, raw[0])
    without_set = [dict(row, completion="SELECT 1") for row in raw]
    selection_b = code.examples.eligible_examples(tokenizer, without_set, settings["max_length"])
    source_ids = [r["row_id"] for r in raw]
    packed_ids = [r.row_id for r in packed]

    sampler_input = [training_example(tokenizer, row) for row in raw]
    epochs = [
        [sample.row_id for batch in code.loop.epoch_batches(sampler_input, settings, episode, len(sampler_input))
         for sample in batch] for episode in range(3)
    ]
    micro_settings = settings | {"microbatch_size": 3}
    samples = sampler_input[:7]
    collected = []
    previous = code.loop.collate

    def observed_collate(chunk, **kwargs):
        collected.extend(item.row_id for item in chunk)
        return previous(chunk, **kwargs)

    code.loop.collate = observed_collate
    try:
        buffers = list(code.loop.batches(samples, micro_settings, code.config.training_pad(tokenizer, settings)))
    finally:
        code.loop.collate = previous
    micro_expected = [e.tokens[e.target_start:] for e in samples]
    micro_actual = [labels[labels.ne(-100)].tolist() for batch in buffers for labels in batch["labels"]]
    return {
        "source_ids": source_ids, "full_selection": packed_ids, "selection_without_set": [e.row_id for e in selection_b],
        "epoch_samples": epochs, "micro_expected": micro_expected, "micro_actual": micro_actual,
        "micro_expected_ids": [item.row_id for item in samples], "micro_actual_ids": collected,
        "input_rows": [(row["row_id"], row["prompt"][-1]["content"], row["completion"]) for row in rows],
        "expected_rows": [(row["row_id"], row["prompt"][-1]["content"], row["completion"]) for row in raw],
        "format": probes_rows, "target_changes_prefix": a.tokens[:a.target_start] != b.tokens[:b.target_start],
    }

def mask_observations(code):
    from _rsi_spider_workspace.data.collator import collate, window
    from _rsi_spider_workspace.data.formatter import Example
    from _rsi_spider_workspace.train.objective import indexed_targets

    examples = [Example([151644, 6001, 20, 21, 1], 2, "a"),
                Example([3007, 151645, 10, 1], 2, "b"),
                Example([3, 8, 17, 18, 22, 1], 2, "c")]
    batch = collate(examples, max_length=16, pad_id=1, multiple=8)
    # Construct the objective boundary independently of the candidate collator.
    def indexes(ids, lengths, boundaries):
        data = torch.tensor(ids)
        columns = torch.arange(data.shape[1])[None, :]
        attention = columns < torch.tensor(lengths)[:, None]
        label = data.masked_fill(~attention | (columns < torch.tensor(boundaries)[:, None]), -100)
        r, p, v = indexed_targets({"input_ids": data, "labels": label, "attention_mask": attention}, 1)
        return [list(items) for items in zip(r.tolist(), p.tolist(), v.tolist())]
    # All targets are distinct, including terminal IDs. A causal-shift bug
    # changes their columns independently of class coalescing.
    shift = indexes([[2, 3, 9, 11, 12, 1, 1], [3, 5, 4, 16, 17, 19, 1]], [5, 6], [2, 3])
    repeated = indexes([[2, 3, 9, 9, 12, 1, 1], [3, 5, 4, 9, 17, 19, 1]], [5, 6], [2, 3])
    artificial = {"input_ids": torch.tensor([[151644, 6001, 17, 1]]),
                  "attention_mask": torch.tensor([[1, 1, 1, 1]]), "labels": torch.tensor([[-100, -100, 17, 1]])}
    moved = code.loop.move(artificial, "cpu")
    return {
        "window_labels": window(examples[0], 8).labels, "input_ids": batch["input_ids"].tolist(),
        "attention": batch["attention_mask"].tolist(), "labels": batch["labels"].tolist(),
        "fixed_target_indexes": shift,
        "repeat_target_indexes": repeated, "moved_input_ids": moved["input_ids"].tolist(),
    }

def projection_observations():
    import _rsi_spider_workspace.train.projection as p

    data = {"input_ids": torch.tensor([[2, 5, 6, 1, 1], [1, 2, 7, 8, 9], [4, 3, 2, 1, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0],
                                            [1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])}
    pos = (torch.tensor([0, 1, 2]), torch.tensor([1, 2, 1]), torch.tensor([4, 8, 7]))
    model = FixedFeatures()
    prior = p.selected_projection
    gather = []

    def intercept(head, states, labels, operation, **kwargs):
        gather.append({"states": states.detach().tolist(), "operation": operation})
        return prior(head, states, labels, operation, **kwargs)
    # Observe the actual consumed hidden gather. Original projection stays in use.
    p.selected_projection = intercept
    try:
        _ = p.spider_loss(model, data, pos, chunk_size=12)
    finally:
        p.selected_projection = prior

    def project(x, labels):
        tensor = torch.tensor(x, dtype=torch.float32)
        return prior(nn.Identity(), tensor, torch.tensor(labels), "ce", chunk_size=16).detach().tolist()

    values = [[2.0, 0.0, -1.0], [0.0, 2.0, -1.0]]
    one_variable = [[2.0, 0.0, -1.0], [7.0, 2.0, -1.0]]
    large = [[0.0, 19.0, -20.0], [0.0, 19.0, 4.0]]
    targets = torch.tensor([2])
    positions = (torch.tensor([0]), torch.tensor([0]), targets)
    single = {"input_ids": torch.tensor([[2, 3, 5]]), "attention_mask": torch.tensor([[1, 1, 1]])}
    scalar0 = float(p.spider_loss(model, single, positions).detach())
    with torch.no_grad():
        model.lm_head.weight[2, 2] += 3
    scalar1 = float(p.spider_loss(model, single, positions).detach())
    return {"gather_input": gather, "base": project(values, [0, 1]), "other": project(one_variable, [0, 1]),
            "alternate_labels": project(values, [2, 1]), "bad_margin": project(large, [0, 2]),
            "target_logit_monotonic": [scalar0, scalar1]}

class LinearTape(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2))

def update_observations(code, settings):
    # Inject only the microbatch tensors and summed differentiable losses at
    # loop.update's boundaries. The candidate's normalization, zeroing,
    # clipping and optimizer-step order are still the real implementation.
    old_pack = code.loop.prepare_batches
    old_loss = code.loop.spider_loss

    def step(prefix, first_signal, limit):
        weights = (2, 5)
        buffers = []
        positions = []
        for i, count in enumerate(weights):
            labels = torch.tensor([[-100] * prefix + [3] * count])
            buffers.append({"input_ids": torch.full_like(labels, i), "labels": labels,
                            "attention_mask": torch.ones_like(labels)})
            slots = torch.arange(count)
            positions.append((slots * 0, slots, slots * 0 + 3))
        model = LinearTape()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.4)

        def mean_source(model, batch, positions, **_):
            is_first = int(batch["input_ids"][0, 0]) == 0
            return model.weight[0] * first_signal if is_first else model.weight[1] * 6.0

        code.loop.prepare_batches = lambda *_: (buffers, positions)
        code.loop.spider_loss = mean_source
        try:
            stats = code.loop.update(model, optimizer, [], settings | {"clip_norm": limit}, 1)
            return {"grad": model.weight.grad.detach().tolist(), "delta": model.weight.detach().tolist(), "stats": stats}
        finally:
            code.loop.prepare_batches = old_pack
            code.loop.spider_loss = old_loss

    return {"small_prefix": step(2, 10.0, 0.0), "large_prefix": step(20, 10.0, 0.0),
            "first_changed": step(2, -12.0, 0.0), "clip": step(2, 10.0, 0.16)}

def compare_export(initial, actual, disk):
    stale = []
    remap = []
    quantized = []
    differed = []
    for name, value in actual.items():
        serialized = disk[name]
        if torch.equal(value, serialized):
            continue
        differed.append(name)
        if torch.equal(serialized, initial[name]):
            stale.append(name)
        if any(other != name and ".layers." in name and other.partition(".layers.")[2].partition(".")[2]
               == name.partition(".layers.")[2].partition(".")[2] and torch.equal(other_value, serialized)
               for other, other_value in actual.items()):
            remap.append(name)
        if torch.equal(value.to(torch.int8).to(value.dtype), serialized):
            quantized.append(name)
    return {"different": differed, "stale": stale, "remap": remap, "quantized": quantized}
