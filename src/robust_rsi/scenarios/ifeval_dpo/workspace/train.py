"""Effective minibatch scheduler and Qwen LoRA setup for the Tülu pair task."""

import random


HP = {"lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "learning_rate": 2e-5}


def load_base(path, *, device):
    import torch
    from transformers import AutoModelForImageTextToText

    model, info = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                    dtype=torch.bfloat16, output_loading_info=True)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete DPO base load")
    model.config.use_cache = False
    model.config.get_text_config().use_cache = False
    return model.to(device)


def construct_model(path, *, device, activation_checkpointing=True):
    from peft import LoraConfig, get_peft_model

    base = load_base(path, device=device)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=HP["lora_r"], lora_alpha=HP["lora_alpha"],
                                          lora_dropout=HP["lora_dropout"], target_modules=["q_proj", "v_proj"]))
    if activation_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device)


def optimizer_for(model):
    import torch

    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=HP["learning_rate"], betas=(0.9, 0.95), weight_decay=0)


def training_order(n, seed):
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order
