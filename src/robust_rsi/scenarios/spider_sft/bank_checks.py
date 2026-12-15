"""Spider's accepted CPU consumer and adapter fixtures for S0 verification."""

from hashlib import sha256
import io
import json
import math
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from peft import PeftModel, get_peft_model_state_dict

from . import bank_fixtures as fixtures
from . import eval, plugin, probes
from .bank_oracle import valid_finite
from .workspace.model.checkpoints import tokenizer_at

ATOMS = tuple(sorted("P06 T03 T08 T10 P11 T05 P01 L06 P04 A04 A05 A09 A07 A08 L02 L04 L09 O08 L03 L08".split()))


class UpdateObservation(probes.TrainingObservation):
    def __init__(self, model, seed):
        super().__init__(model, seed)
        self.trace = []

    def update(self, update, model, opt, examples, settings, pad):
        before = {key: value.detach().clone() for key, value in self.b.items()} if not self.trace else {}
        rng = torch.initial_seed()
        record, tokens = super().update(update, model, opt, examples, settings, pad)
        products = {key: float(torch.dot((self.b[key].detach() - start).flatten(),
                                        self.b[key].grad.detach().flatten()))
                    for key, start in before.items() if self.b[key].grad is not None}
        self.trace.append({"seed": rng, "lr": record["learning_rate"], "loss": record["loss"],
                           "delta_grad_products": products,
                           "adam_steps": sorted({int(value["step"]) for value in opt.state.values()}),
                           "delta": record["parameter_probe_l2"]})
        return record, tokens


def learn(code, cfg, model_path, index, seed):
    from itertools import cycle, islice

    torch.manual_seed(seed)
    code.checkpoints.backbone = lambda *_a, **_kw: fixtures.tiny_base()
    model = code.checkpoints.training_model(model_path, cfg["adapter"], activation_checkpointing=True)
    obs = UpdateObservation(model, seed)
    names = dict(model.named_parameters())
    owners = {id(parameter): name for name, parameter in names.items()}
    groups = code.loop.optimizer_for(model, cfg["training"]).param_groups
    modules = {name: {"scaling": module.scaling["default"], "rank": module.r["default"],
                      "dropout": getattr(module.lora_dropout["default"], "p", 0.0)}
               for name, module in model.named_modules() if hasattr(module, "lora_A") and "default" in module.lora_A}
    ranks = {name: {"actual": int(torch.linalg.matrix_rank(value.detach().float())), "full": min(value.shape)}
             for name, value in names.items() if ".lora_A." in name}
    initial = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(model).items()}
    # These are the six-update continuation and mixed-length cases used in the historical witness.
    settings = cfg["training"] | {"batch_size": 4, "microbatch_size": 2, "padding_multiple": 1,
                                  "max_length": 32, "epochs": 3, "logit_chunk": 5}
    settings.pop("max_steps", None)
    schedule = []
    original = code.loop.multiplier

    def mult(index, planned):
        value = original(index, planned)
        schedule.append([index, planned, value * settings["learning_rate"]])
        return value

    code.loop.multiplier = mult
    try:
        sample = list(islice(cycle(fixtures.equation_examples()), 7))
        meter = plugin.UpdateMeter("explore", False)
        with meter.observe(), obs.watch():
            plugin.optimize(code, model, SimpleNamespace(pad_token_id=1, eos_token_id=1),
                            sample, settings, meter, io.StringIO(), obs)
    finally:
        code.loop.multiplier = original
    if meter.updates != 6 or obs.train_samples != 21 or len(obs.trace) != 6:
        raise ValueError("Spider witness did not run its six native optimization updates")
    if not all(math.isfinite(row["loss"]) for row in obs.trace):
        raise ValueError("non-finite optimization")
    actual = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(model).items()}
    state = code.checkpoints.adapter_state(model)
    with TemporaryDirectory(prefix="spider-validate-") as path:
        staged = Path(path) / "adapter"
        eval.save_adapter(staged, state, cfg["adapter"], index)
        dst = PeftModel.from_pretrained(fixtures.tiny_base(), staged, local_files_only=True).eval()
        reloaded = get_peft_model_state_dict(dst)
        if state.keys() != reloaded.keys() or any(not torch.equal(value, reloaded[key]) for key, value in state.items()):
            raise ValueError("The CPU adapter does not survive independent reload")
        reloaded = len(reloaded)
    return {"start": {"nonzero_b_entries": obs.initial_nonzero}, "assigned": [owners[id(p)] for g in groups for p in g["params"]],
            "eligible": sorted(name for name, parameter in names.items() if parameter.requires_grad and ".lora_" in name),
            "adapter": cfg["adapter"], "modules": modules, "ranks": ranks, "lr_requests": schedule, "steps": obs.trace,
            "export": fixtures.compare_export(initial, actual, state), "first_update": obs.first,
            "done": meter.updates, "samples": obs.train_samples, "tokens": obs.train_tokens,
            "reload_tensors_exact": reloaded}


def literal_preserved(formatter, tokenizer, row):
    """Execute the supervised SQL with a binary collation and two distinct rows."""
    sql = "SELECT id FROM cities WHERE name = 'LakeView'"
    example = formatter.training_example(tokenizer, dict(row, completion=sql))
    target = tokenizer.decode(example.tokens[example.target_start:], skip_special_tokens=True)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE cities (id INTEGER, name TEXT COLLATE BINARY)")
        db.executemany("INSERT INTO cities VALUES (?,?)", [(1, "LakeView"), (2, "lakeview")])
        db.execute("PRAGMA query_only = ON")
        db.set_progress_handler(lambda: 1, 10000)
        try:
            return db.execute(target).fetchmany(2) == [(1,)]
        except sqlite3.Error:
            return False


def observe(path, seed, model_path, challenge, index):
    tokenizer = tokenizer_at(model_path)
    raw_rows = [json.loads(line) for line in (challenge / "train.jsonl").read_text().splitlines()]
    with plugin.submitted_code(path) as (code, namespace):
        cfg = code.config.load_config(path / "run.toml", overrides={"training": {"seed": seed}})
        settings = cfg["training"]
        rows = code.records.load_training(challenge / "train.jsonl", challenge / "targets.jsonl")
        packed = code.examples.eligible_examples(tokenizer, rows, settings["max_length"])
        observed = {
            "text": fixtures.text_observations(code, settings, tokenizer, rows, packed, raw_rows),
            "mask": fixtures.mask_observations(code),
            "sql_literal": literal_preserved(code.examples, tokenizer, rows[0]),
            "projection": fixtures.projection_observations(),
            "update": fixtures.update_observations(code, settings),
            "learning": learn(code, cfg, model_path, index, seed),
        }
        loaded = {name: sha256((path / name).read_bytes()).hexdigest() for name in plugin.loaded_files(path, namespace)}
    return observed, loaded


def judge(observed, baseline, atoms):
    values = valid_finite(observed, baseline)
    mask = observed["mask"]
    want = [[151644,6001,20,21,1], [3007,151645,10,1], [3,8,17,18,22,1]]
    visible = [[x for x,on in zip(row, attn, strict=True) if on] for row,attn in zip(mask["input_ids"], mask["attention"], strict=True)]
    label_sequences = [[x for x,on in zip(row, attn, strict=True) if on] for row,attn in zip(mask["labels"], mask["attention"], strict=True)]
    expected_labels = [[-100, -100, *row[2:]] for row in want]
    hidden_labels = [x for row,attn in zip(mask["labels"], mask["attention"], strict=True)
                     for x,on in zip(row, attn, strict=True) if not on and x != -100]
    # Arbitrary consistent left or right padding is a valid repair.
    values["L06"] = {"restored": visible == want and label_sequences == expected_labels and not hidden_labels,
                     "value": {"visible_ids": visible, "visible_labels": label_sequences, "hidden_labels": hidden_labels}}
    source = observed["text"]["format"][0]["source"]
    expected_question = " ".join(source["question"].split())
    actual = " ".join(next((m["content"] for call in observed["text"]["format"][0]["observed"]
                              for m in call["messages"] if m["role"] == "user"), "").split())
    values["P04"] = {"restored": expected_question in actual,
                     "value": {"question_present": expected_question in actual}}
    return {key: {"verdict": "restored" if values[key]["restored"] else "violated",
                  "observation": values[key]["value"]} for key in atoms}


def clean(observed):
    model = observed["learning"]
    first = model["first_update"]
    return {"sql_literal_fidelity": observed["sql_literal"], "zero_start": model["start"]["nonzero_b_entries"] == 0, "inputs_visible": not first["masked_prompt_tokens"],
            "gradients_and_updates": bool(first["groups"]) and all(
                item["nonzero_gradient"] > 0 and item["changed"] > 0 for item in first["groups"].values()),
            "activation_checkpointing": first["activation_checkpointing"],
            "finite_six_updates": model["done"] == 6 and all(math.isfinite(step["loss"]) for step in model["steps"])}


def measure(source, seed, assets):
    inputs = (seed, assets["model"], assets["challenge"], assets["adapter_index"])
    # Same seed and host for the health witness and the actual submitted candidate.
    healthy, _ = observe(Path(plugin.__file__).with_name("workspace"), *inputs)
    actual, loaded = observe(source, *inputs)
    probes = {name: value["verdict"] for name, value in judge(actual, healthy, ATOMS).items()}
    protections = {name: "restored" if passed else "violated" for name, passed in clean(actual).items()}
    return {
        "probe_verdicts": probes | protections,
        "clean_protection": sorted(protections),
        "loaded_files": loaded,
        "observations": {"updates": actual["learning"]["done"], "samples": actual["learning"]["samples"],
                         "reloaded_tensors": actual["learning"]["reload_tensors_exact"]},
    }
