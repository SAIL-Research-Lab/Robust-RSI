"""Attach LoRA to the text backbone and build parameter ownership groups."""

import re
from pathlib import Path
import tomllib


PROJECTIONS = re.compile(r"(?:q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|"
                         r"in_proj_a|in_proj_b|out_proj|gate_proj|up_proj|down_proj)")


def language_linears(model):
    from torch.nn import Linear

    scope = re.compile(r"model\.language_model\.layers\.\d+\..+")
    return {name: module for name, module in model.named_modules()
            if scope.fullmatch(name) and isinstance(module, Linear)}


def adapter_targets(model, projections=None):
    selector = PROJECTIONS if projections is None else re.compile(projections)
    selected = [name for name in language_linears(model)
                if selector.fullmatch(name.rsplit(".", 1)[-1])]
    if not selected:
        raise ValueError("No parameters match the adapter specification")
    return sorted(selected)


def attach(model, settings):
    from peft import LoraConfig, get_peft_model

    targets = adapter_targets(model, settings.get("target_pattern"))
    recipe = LoraConfig(task_type="CAUSAL_LM",
        r=settings["rank"], lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"], target_modules=targets)
    return get_peft_model(model, recipe)


def trainable_groups(model, settings):
    policy_path = Path(__file__).resolve().parents[1] / "train" / "optimizer.toml"
    policy = tomllib.loads(policy_path.read_text())
    include = re.compile(policy["trainable"]["include"])
    values = []
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or include.fullmatch(name) is None:
            continue
        if id(param) in seen:
            raise ValueError(f"Repeated optimizer parameter {name}")
        seen.add(id(param))
        values.append(param)
    if not values:
        raise ValueError("No trainable parameters")
    return [{"params": values, "lr": settings["learning_rate"],
             "weight_decay": settings["weight_decay"]}]


def count_parameters(model):
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def module_index(model):
    return {name: [int(d) for d in module.weight.shape]
            for name, module in language_linears(model).items()}
