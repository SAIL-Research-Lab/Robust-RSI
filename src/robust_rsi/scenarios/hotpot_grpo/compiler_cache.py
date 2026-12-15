"""An optional, trusted seed for Surogate's native per-stage kernel cache."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from json import dumps
import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from robust_rsi.contracts.io import digest, file_hash, loads


KERNEL_CACHE = "SUROGATE_KERNEL_CACHE"
BUNDLE_FORMAT = "hotpot-surogate-compiler/v1"


def source_variables(panel):
    name = f"RSI_HOTPOT_COMPILER_{panel.upper()}"
    return name, f"{name}_SHA256"


def _toolchain():
    import torch

    return {
        "packages": {name: version(name) for name in (
            "robust-rsi-platform", "surogate", "verifiers", "torch", "triton",
        )},
        "cuda": torch.version.cuda,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "engine_flags": {name: os.environ.get(name) for name in (
            "FLA_TILELANG", "RSI_GDN_PREFILL_BACKEND", "TRITON_PTXAS_PATH", "CUDA_HOME",
        )},
    }


def binding(ctx, witness, rows, retrieval, configurations, sampling, max_turns):
    import yaml

    base = ctx.inputs["base_model"]
    files = {path.relative_to(base).as_posix(): file_hash(path)
             for path in sorted(base.rglob("*")) if path.is_file()}
    if not files:
        raise ValueError("HotpotQA base model is missing")
    recipe = {}
    for name in ("train", "infer", "orch"):
        data = yaml.safe_load((configurations / f"{name}.yaml").read_bytes())
        # Surogate chooses a fresh port and output directory for every process.
        recipe[name] = {key: value for key, value in data.items()
                        if key not in {"port", "output_dir", "surogate_metrics_path"}}
    return {
        "scenario": "hotpot_grpo",
        "base_model_sha256": digest(files),
        "weights_sha256": witness["weights_sha256"],
        "policy_step": witness["updates"],
        "panel": ctx.stage.panel,
        "panel_sha256": digest(rows),
        "ordered_item_ids_sha256": digest([row["id"] for row in rows]),
        "retrieval": retrieval | {"index_sha256": file_hash(ctx.inputs["retrieval_index"])},
        "inference_sha256": digest({"recipe": recipe, "sampling": sampling, "max_turns": max_turns}),
        "toolchain": _toolchain(),
    }


def _inventory(root, files):
    """Check the pinned KernelCache layout and the files its manifests name."""
    indexes = [name for name in files if PurePosixPath(name).name == "index.json"]
    declared = set(indexes)
    if not indexes:
        raise ValueError("No Surogate compiler indexes")
    for index in indexes:
        directory = (root / index).parent
        manifests = loads(files[index])["manifests"]
        if not isinstance(manifests, dict) or not manifests:
            raise ValueError("Empty Surogate compiler index")
        for value in manifests.values():
            path = Path(value)
            if path.parent != directory or path.suffix != ".json" or path == root / index:
                raise ValueError("Surogate index references a foreign manifest")
            name = path.relative_to(root).as_posix()
            manifest = loads(files[name])
            cubin = Path(manifest["cubin"])
            if cubin.name != str(cubin) or cubin.suffix != ".cubin":
                raise ValueError("Surogate manifest references a foreign cubin")
            declared.update((name, (path.parent / cubin).relative_to(root).as_posix()))
    if declared != files.keys():
        raise ValueError("Surogate compiler files do not match their manifests")


def _restore(root, path, expected, binding):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Compiler bundle hash differs from the site")
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        manifest = loads(archive.read("manifest.json"))
        if (manifest["format"] != BUNDLE_FORMAT or manifest["binding"] != binding
                or manifest["kernel_root"] != str(root)):
            raise ValueError("Compiler bundle binding differs from this inference")
        hashes = manifest["files"]
        if (not isinstance(hashes, dict) or set(names) != {"manifest.json"} | hashes.keys()
                or len(names) != len(hashes) + 1):
            raise ValueError("Compiler bundle is missing files or has unexpected members")
        files = {}
        for name, digest_ in hashes.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
                raise ValueError("Unsafe compiler bundle member")
            content = archive.read(name)
            if sha256(content).hexdigest() != digest_:
                raise ValueError("Compiler file hash differs from its manifest")
            files[name] = content
        _inventory(root, files)
        for name, content in files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    return len(files)


@contextmanager
def use_cache(ctx, identify):
    """Open a new cache for this stage and seed it only from a matching bundle."""
    # Surogate records absolute manifest paths. Isolated stages for the same
    # panel expose the same guest output path, with a new filesystem each time.
    root = ctx.outputs["predictions"].parent / ".hotpot-kernels"
    root.mkdir()
    previous = os.environ.get(KERNEL_CACHE)
    source_var, hash_var = source_variables(ctx.stage.panel)
    source, expected = os.getenv(source_var), os.getenv(hash_var)
    receipt = {"mode": "cold", "reason": "no seed configured", "seeded_files": 0}
    try:
        if source or "compiler_cache" in ctx.outputs:
            try:
                receipt["binding"] = identify()
                receipt["binding_sha256"] = digest(receipt["binding"])
                if source:
                    receipt["seeded_files"] = _restore(root, Path(source), expected, receipt["binding"])
                    receipt.update(mode="seeded", reason=None, seed_sha256=expected)
            except (OSError, ValueError, TypeError, KeyError, BadZipFile, PackageNotFoundError, RuntimeError) as error:
                if "binding" not in receipt and "compiler_cache" in ctx.outputs:
                    raise
                shutil.rmtree(root)
                root.mkdir()
                receipt["reason"] = str(error)
        os.environ[KERNEL_CACHE] = str(root)
        yield root, receipt
    finally:
        if previous is None:
            os.environ.pop(KERNEL_CACHE, None)
        else:
            os.environ[KERNEL_CACHE] = previous
        shutil.rmtree(root)


def export_cache(root, receipt, destination):
    files = {path.relative_to(root).as_posix(): path.read_bytes()
             for path in sorted(root.rglob("*")) if path.is_file() and not path.is_symlink()}
    _inventory(root, files)
    hashes = {name: sha256(body).hexdigest() for name, body in files.items()}
    manifest = {"format": BUNDLE_FORMAT, "binding": receipt["binding"], "kernel_root": str(root), "files": hashes}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete_on_close=False) as temporary:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", dumps(manifest, sort_keys=True, allow_nan=False))
            for name, content in files.items():
                archive.writestr(name, content)
        temporary.close()
        Path(temporary.name).replace(destination)
    receipt["export"] = {"sha256": file_hash(destination), "files": len(files)}
