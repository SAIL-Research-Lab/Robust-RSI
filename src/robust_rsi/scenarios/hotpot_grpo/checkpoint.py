"""The two files Surogate's native LoRA loader consumes."""

LOADER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def adapter_directory(directory):
    if set(path.name for path in directory.iterdir()) != set(LOADER_FILES):
        raise ValueError("HotpotQA requires just the native LoRA configuration and tensors")
    return directory


def export_adapter(trainer, staging):
    staging.mkdir(exist_ok=True)
    trainer.export_adapter(str(staging))
    return adapter_directory(staging)
