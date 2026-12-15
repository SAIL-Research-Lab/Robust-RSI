"""R4 implementation surface; a migrated scenario includes all its private helpers."""
import ast
from importlib.util import resolve_name
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / "src" / "robust_rsi"
SURFACE = ("contracts/*.py", "clusters/**/*.py", "runtime/**/*.py", "scenarios/base.py",
           "core/cli.py", "core/runner.py", "core/ledger.py", "core/protocol.py",
           "core/lab.py", "core/faults.py", "core/evidence.py", "core/paired.py",
           "agent/controller.py", "agent/prompts.py", "agent/providers/**/*.py")
FORBIDDEN = ("AILAB_", "/mnt/shared-storage", "/gpfs/", "/home/")


def imports(node, package):
    if isinstance(node, ast.Import):
        return [item.name for item in node.names]
    if isinstance(node, ast.ImportFrom):
        base = resolve_name("." * node.level + (node.module or ""), package)
        return [base + "." + item.name for item in node.names]
    return []


def permitted(name, layer, seat):
    root, _, target = name.partition(".")
    if root != "robust_rsi":
        return layer != "contracts" or root in sys.stdlib_module_names
    allowed = ["contracts", layer]
    if layer == "scenarios":
        allowed = ["contracts", "scenarios.base"] + ([f"scenarios.{seat}"] if seat else [])
    if layer == "core":
        allowed.extend(("clusters.base", "runtime.base", "scenarios.base"))
    if layer == "agent":
        allowed.append("core.lab")
    return any(target == prefix or target.startswith(prefix + ".") for prefix in allowed)


def test_import_boundaries():
    files = {path for pattern in SURFACE for path in ROOT.glob(pattern)}
    for plugin in ROOT.glob("scenarios/*/plugin.py"):
        files.update(plugin.parent.rglob("*.py"))
    violations = []
    for path in sorted(files):
        parts = path.relative_to(ROOT).parts
        layer = parts[0]
        package = ".".join(("robust_rsi", *parts[:-1]))
        for node in ast.walk(ast.parse(path.read_text())):
            for name in imports(node, package):
                if not permitted(name, layer, parts[1] if len(parts) > 2 else None):
                    violations.append(f"{path}:{node.lineno}: import {name}")
            if layer != "clusters" and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if any(marker in node.value for marker in FORBIDDEN):
                    violations.append(f"{path}:{node.lineno}: site-specific literal")
    assert not violations, "\n".join(violations)
