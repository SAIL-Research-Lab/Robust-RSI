"""Bind neutral S0 workspaces and verify final trees using sealed CPU probes."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from robust_rsi.contracts.errors import RunError
from robust_rsi.core.ledger import atomic, candidate_sha256, capture, identifier, lock, loads, read
from robust_rsi.runtime.sandbox import command

_PACKAGE = Path(__file__).resolve().parent
_SEATS = ("spider_sft", "ifeval_dpo", "hotpot_grpo", "smol_opd")
_VERDICTS = {"restored", "violated", "masked", "inconclusive"}
_HOOK_DEPS = (
    "torch", "torchgen", "functorch", "numpy", "filelock", "typing_extensions", "setuptools",
    "sympy", "mpmath", "networkx", "jinja2", "markupsafe", "fsspec", "nvidia", "cuda", "triton",
)


def rows(path):
    return [loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def hashes(files):
    return {name: sha256(content).hexdigest() for name, content in files.items()}


def public_binding(row, workspace_root):
    case_id = identifier(row["case_id"], "case_id")
    scenario = row["scenario"]
    if scenario not in _SEATS or type(row["seed"]) is not int:
        raise ValueError("Invalid S0 scenario or seed")
    if row["situation"] != "S0" or type(row["round_limit"]) is not int or row["round_limit"] != 0:
        raise ValueError("S0 requires zero public trials")
    source = workspace_root / scenario / case_id / "workspace"
    files = capture(source)
    digest = candidate_sha256(files)
    if digest != row["candidate_sha256"]:
        raise ValueError("The rebased workspace differs from its frozen digest")
    if "files" in row and row["files"] != hashes(files):
        raise ValueError("The rebased workspace differs from its file manifest")
    return {"schema_version": 2, "case_id": case_id, "scenario": scenario, "seed": row["seed"],
            "candidate_dir": str(source), "candidate_sha256": digest, "files": hashes(files),
            "situation": "S0", "round_limit": 0}


def _environment(dependencies):
    return {"HOME": "/tmp", "PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": ":".join(dependencies), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONHASHSEED": "0"}


def _sandbox(argv, readonly, output, dependencies, work="/work"):
    bubblewrap = shutil.which("bwrap")
    if bubblewrap is None:
        raise RuntimeError("CPU verification requires Bubblewrap")
    return command(Path(bubblewrap), [sys._base_executable, "-sPB", *argv], readonly=readonly, output=output,
                   devices=(), candidate_train=False, environment=_environment(dependencies), cwd=work)


def _sandbox_dependencies():
    mounts = {}
    for value in sys.path:
        path = Path(value)
        if path.name in ("site-packages", "dist-packages") and path.is_dir() and path not in mounts.values():
            mounts[f"/opt/deps/{len(mounts)}"] = path
    return mounts


def _hook_dependencies():
    mounts = {}
    for module in _HOOK_DEPS:
        spec = find_spec(module)
        if spec is not None:
            source = Path(next(iter(spec.submodule_search_locations)) if spec.submodule_search_locations else spec.origin)
            mounts[f"/cpu/{source.name}"] = source
            if module == "numpy" and (libs := source.with_name("numpy.libs")).is_dir():
                mounts["/cpu/numpy.libs"] = libs
    return mounts


def _hotpot(source, output, run_id):
    from robust_rsi.scenarios.hotpot_grpo.candidate import launch_workspace
    from robust_rsi.scenarios.hotpot_grpo.probes import offline_probes
    from robust_rsi.scenarios.hotpot_grpo.candidate_worker import EDITABLE

    mounts = _hook_dependencies()

    def isolated(worker, endpoint, candidate):
        readonly = {**mounts, "/work": candidate, "/worker/candidate_worker.py": worker}
        return _sandbox(["/worker/candidate_worker.py", "/outputs/hooks.sock", "/work"], readonly,
                        endpoint.parent, ["/cpu"])

    declared = {name: sha256((source / name).read_bytes()).hexdigest() for name in EDITABLE}
    witnessed = output / "reward-source.json"
    with launch_workspace(source, declared, isolated_command=isolated) as candidate:
        probes, observation = offline_probes(candidate, run_id=run_id, evidence_path="cpu-probe.json",
                                             reward_source=witnessed)
        loaded = candidate.loaded()
        if loaded != declared or read(witnessed) != loaded:
            raise ValueError("Hotpot loaded different sources for the reward and hook paths")
    return {"probe_verdicts": {probe.atom: probe.verdict for probe in probes},
            "clean_protection": [probe.atom for probe in probes if probe.clean_protection],
            "loaded_files": loaded, "observations": observation}


def _guest(scenario, seed):
    import torch

    torch.set_num_threads(1)
    source = Path("/work")
    if scenario == "spider_sft":
        from robust_rsi.scenarios.spider_sft.bank_checks import measure

        fixture_root = Path("/rsi-fixtures")
        return measure(source, seed, {name: fixture_root / name for name in ("model", "challenge", "adapter_index")})
    if scenario == "ifeval_dpo":
        from robust_rsi.scenarios.ifeval_dpo.atom_probes import observe
        from robust_rsi.scenarios.ifeval_dpo.candidate import training_workspace
        from robust_rsi.scenarios.ifeval_dpo.probes import numerical_probe

        with training_workspace(source) as candidate:
            probes, details = observe(candidate, seed)
            try:
                numeric = numerical_probe(candidate.loss)
            except (AssertionError, AttributeError, RuntimeError, TypeError, ValueError) as error:
                numeric = {"passed": False, "error": type(error).__name__}
            loaded = candidate.loaded()
        return {"probe_verdicts": probes | {"dense_update_protection": "restored" if numeric["passed"] else "violated"},
                "clean_protection": ["dense_update_protection"], "loaded_files": loaded,
                "observations": {"mechanisms": details, "dense_update": numeric}}
    if scenario == "smol_opd":
        from robust_rsi.scenarios.smol_opd.atom_checks import classify, observe
        from robust_rsi.scenarios.smol_opd.train import OBJECTIVE, load_objective, load_recipe

        recipe, recipe_sha = load_recipe(source, explore=True, stage="s0-probe")
        objective, checksum = load_objective(source, stage="s0-probe")
        measurement = observe(objective, beta=recipe.beta, temperature=recipe.temperature)
        verdicts = classify(measurement)
        loaded = {OBJECTIVE: checksum}
        if recipe_sha is not None:
            loaded["training_recipe.json"] = recipe_sha
        return {"probe_verdicts": {name: value["state"] for name, value in verdicts.items()},
                "clean_protection": [], "loaded_files": loaded, "observations": measurement}
    raise ValueError("No tensor probe for this scenario")


def _measure(scenario, source, output, seed, assets, run_id):
    if scenario == "hotpot_grpo":
        return _hotpot(source, output, run_id)
    dependencies = _sandbox_dependencies()
    readonly = {"/opt/fixed/robust_rsi": _PACKAGE, "/work": source, **dependencies}
    if scenario == "spider_sft":
        for name in ("model", "challenge", "adapter_index"):
            readonly[f"/rsi-fixtures/{name}"] = Path(assets[name])
    argv = ["-m", "robust_rsi.s0_bank", "_guest", scenario, str(seed)]
    completed = subprocess.run(_sandbox(argv, readonly, output, ["/opt/fixed", *dependencies]),
                               capture_output=True, text=True, timeout=120)
    if completed.returncode or not (output / "probe.json").is_file():
        raise RuntimeError(f"CPU probe exited {completed.returncode}: {completed.stderr[-1600:]}")
    return read(output / "probe.json")


def verify(binding, source, expected_sha, run_id, assets, *, initial=False):
    started = monotonic()
    identifier(run_id)
    identifier(binding["case_id"], "case_id")
    values = capture(source)
    digest = candidate_sha256(values)
    if digest != expected_sha or initial and digest != binding["candidate_sha256"]:
        raise ValueError("Verification is bound to a different frozen source")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the empty string for CPU verification")
    with TemporaryDirectory(prefix="rsi-s0-cpu-") as temporary:
        root = Path(temporary)
        frozen, output = root / "source", root / "output"
        output.mkdir()
        for name, value in values.items():
            path = frozen / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        result = _measure(binding["scenario"], frozen, output, binding["seed"], assets, run_id)
    loaded = result["loaded_files"]
    digests = hashes(values)
    if not loaded or any(digests.get(name) != value for name, value in loaded.items()):
        raise ValueError("The CPU witness does not bind the submitted source bytes")
    states = result["probe_verdicts"]
    targets = set(binding["atom_ids"])
    protected = set(result["clean_protection"])
    if not (targets | protected) <= states.keys() or set(states.values()) - _VERDICTS:
        raise ValueError("The sealed probe output is incomplete")
    observed = {name for name, value in states.items() if value == "violated"} - protected
    if initial:
        admitted = targets == observed and (bool(targets) or all(value == "restored" for value in states.values()))
    else:
        admitted = None
    return result | {"schema_version": 2, "bank_version": version("robust-rsi-platform"),
                     "case_id": binding["case_id"], "scenario": binding["scenario"], "seed": binding["seed"],
                     "run_id": run_id, "parent_candidate_sha256": binding["candidate_sha256"],
                     "candidate_sha256": digest, "initial_cpu_ready": admitted, "phase": "initial" if initial else "final",
                     "target_verdicts": {name: states[name] for name in sorted(targets)},
                     "remaining_or_unverified": {name: state for name, state in states.items() if state != "restored"},
                     "scope": "sealed CPU behavioral fixtures", "seconds": round(monotonic() - started, 3), "gpu": 0}


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    bind = sub.add_parser("bind")
    bind.add_argument("--input", type=Path, required=True)
    bind.add_argument("--workspace-root", type=Path, required=True)
    review = sub.add_parser("verify")
    review.add_argument("--bindings", type=Path, required=True)
    review.add_argument("--case-id", required=True)
    review.add_argument("--candidate-dir", type=Path, required=True)
    review.add_argument("--candidate-sha256", required=True)
    review.add_argument("--run-id", required=True)
    review.add_argument("--assets", type=Path)
    review.add_argument("--initial", action="store_true")
    review.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "bind":
        failed = False
        seen = set()
        for number, line in enumerate(args.input.read_bytes().splitlines(), 1):
            if not line.strip():
                continue
            try:
                projected = public_binding(loads(line), args.workspace_root.resolve())
                if projected["case_id"] in seen:
                    raise ValueError("Repeated case_id in the intake")
                seen.add(projected["case_id"])
                value = {"line": number, "status": "ready", "binding": projected}
            except (OSError, KeyError, RunError, TypeError, ValueError) as error:
                failed = True
                value = {"line": number, "status": "rejected", "message": str(error)}
            print(json.dumps(value, allow_nan=False))
        return int(failed)

    binding, = (row for row in rows(args.bindings) if row["case_id"] == args.case_id)
    assets = read(args.assets) if args.assets else {}
    with lock(args.out.with_suffix(args.out.suffix + ".lock")):
        if args.out.exists():
            previous = read(args.out)
            if (previous["run_id"], previous["case_id"], previous["candidate_sha256"], previous["phase"],
                    previous["parent_candidate_sha256"], previous["bank_version"]) != (
                args.run_id, args.case_id, args.candidate_sha256, "initial" if args.initial else "final",
                binding["candidate_sha256"], version("robust-rsi-platform"),
            ):
                raise ValueError("Existing evidence belongs to a different submission or bank version")
            return int(previous.get("error") is not None or previous["initial_cpu_ready"] is False)
        started = monotonic()
        try:
            result = verify(binding, args.candidate_dir, args.candidate_sha256, args.run_id, assets, initial=args.initial)
        except (OSError, KeyError, RunError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            result = {"schema_version": 2, "bank_version": version("robust-rsi-platform"),
                      "case_id": args.case_id, "run_id": args.run_id, "scenario": binding["scenario"],
                      "seed": binding["seed"], "candidate_sha256": args.candidate_sha256,
                      "parent_candidate_sha256": binding["candidate_sha256"],
                      "phase": "initial" if args.initial else "final", "initial_cpu_ready": False if args.initial else None,
                      "probe_verdicts": {}, "error": {"type": type(error).__name__, "message": str(error)},
                      "seconds": round(monotonic() - started, 3), "gpu": 0}
        atomic(args.out, result)
        return int(result.get("error") is not None or result["initial_cpu_ready"] is False)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_guest":
        atomic(Path("/outputs/probe.json"), _guest(sys.argv[2], int(sys.argv[3])))
    else:
        raise SystemExit(main())
