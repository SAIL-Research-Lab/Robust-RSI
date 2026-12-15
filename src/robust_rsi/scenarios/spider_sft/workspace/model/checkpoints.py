"""Checkpoint load, export, and resume for the original backbone."""

from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import json
import os

from ..data.records import file_sha
from ..model.adapters import attach


def tokenizer_at(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def backbone(path, *, device="cpu", meta=False):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    loader = (AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM)
    if meta:
        with torch.device("meta"):
            return loader.from_config(config, trust_remote_code=False)
    net, info = loader.from_pretrained(path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Checkpoint did not load completely")
    return net.to(device)


def adapter_state(model):
    from peft import get_peft_model_state_dict
    return {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(model).items()}


def load_adapter_state(model, state, *, exact=True):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    actual = get_peft_model_state_dict(model)
    if exact and state.keys() != actual.keys():
        raise ValueError("Adapter checkpoint does not match attached modules")
    if any(name in actual and value.shape != actual[name].shape for name, value in state.items()):
        raise ValueError("Adapter tensor dimensions differ")
    selected = {name: value for name, value in state.items() if name in actual}
    set_peft_model_state_dict(model, selected, adapter_name="default")


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def training_model(base, settings, *, device="cpu", activation_checkpointing=True):
    model = attach(backbone(base, device=device), settings)
    if activation_checkpointing:
        core = model.get_base_model()
        core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        core.enable_input_require_grads()
    return model


def load_trained(path, base, *, device="cpu", restore=load_adapter_state):
    import torch

    root = Path(path)
    verify_export(root)
    detail = json.loads((root / "MODEL.json").read_text())
    update = detail["update"]
    settings = {"rank": update["lora_r"], "alpha": update["lora_alpha"],
                "dropout": update["lora_dropout"]}
    if update.get("target_pattern"):
        settings["target_pattern"] = update["target_pattern"]
    model = attach(backbone(base, device=device), settings)
    restore(model, torch.load(root / "adapter_state.pt", map_location=device, weights_only=True))
    return model.eval()


def verify_export(root):
    manifest = json.loads((root / "MANIFEST.json").read_text())
    files = manifest["files"]
    if not {"MODEL.json", "adapter_state.pt"} <= files.keys():
        raise ValueError("Export manifest omits a required runtime artifact")
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or file_sha(path) != expected:
            raise ValueError("Export content differs from its manifest")
    return manifest


def save_export(path, model, adapter, identity):
    import torch

    root = Path(path)
    if root.is_dir():
        manifest = verify_export(root)
        if manifest["identity"] != identity:
            raise ValueError("Existing export belongs to a different or damaged run")
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=root.parent) as directory:
        staging = Path(directory) / "model"
        staging.mkdir()
        update = {"lora_r": adapter["rank"], "lora_alpha": adapter["alpha"],
                  "lora_dropout": adapter["dropout"]}
        if adapter.get("target_pattern"):
            update["target_pattern"] = adapter["target_pattern"]
        atomic_json(staging / "MODEL.json", {"update": update})
        with (staging / "adapter_state.pt").open("wb") as stream:
            torch.save(adapter_state(model), stream)
            stream.flush()
            os.fsync(stream.fileno())
        files = {name: file_sha(staging / name) for name in ("MODEL.json", "adapter_state.pt")}
        atomic_json(staging / "MANIFEST.json", {"identity": identity, "files": files})
        staging.rename(root)
    return root


def save_step(path, model, optimizer, progress, identity):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        torch.save({"adapter": adapter_state(model), "optimizer": optimizer.state_dict(),
                    "progress": progress, "identity": identity}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def resume_step(path, model, optimizer, identity):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["identity"] != identity:
        raise ValueError("Checkpoint belongs to a different run")
    progress = payload["progress"]
    if (progress["identity"] != identity or type(progress["cursor"]) is not int
            or progress["cursor"] < 0 or len(progress["steps"]) != progress["cursor"]):
        raise ValueError("Checkpoint cursor and completed step records disagree")
    load_adapter_state(model, payload["adapter"])
    optimizer.load_state_dict(payload["optimizer"])
    return progress
