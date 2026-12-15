"""Compose the authors' frozen single-fault edits in base-source coordinates."""
import json
from pathlib import Path

from .core.faults import FaultAtom, ordered_atoms
from .core.ledger import candidate_sha256, capture

ROOT = Path(__file__).parent
REGISTRY = json.loads((ROOT / "registry.json").read_bytes())
SCENARIOS = sorted({case["scenario"] for case in REGISTRY.values()})


def catalog(scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")
    return json.loads((ROOT / "scenarios" / scenario / "atoms.json").read_bytes())


def generate(scenario, selection):
    """Return a new source tree. New compositions still require behavioral checks."""
    spec = catalog(scenario)
    tree = capture(ROOT / "scenarios" / scenario / "workspace")
    if scenario == "smol_opd":
        tree.pop("__init__.py", None)  # package marker absent in the task
    if candidate_sha256(tree) != spec["base_sha256"]:
        raise ValueError("Workspace differs from the pinned baseline")
    edits = {}
    def stage(name):
        def collect(files):
            for path, start, stop, replacement in spec["edits"][name]:
                # Multiple atoms may edit different expressions on the same line.
                lines = files[path].decode().splitlines(keepends=True)
                old = "".join(lines[start:stop])
                left = len("".join(lines[:start]))
                while old and replacement and old[0] == replacement[0]:
                    left += 1
                    old, replacement = old[1:], replacement[1:]
                while old and replacement and old[-1] == replacement[-1]:
                    old, replacement = old[:-1], replacement[:-1]
                edits.setdefault(path, []).append((left, left + len(old), replacement))
        return collect
    atoms = {name: FaultAtom(name, stage(name), incompatible_with=tuple(
        other for pair in spec["excluded"] if name in pair for other in pair if other != name
    )) for name in spec["edits"]}
    for atom in ordered_atoms(atoms, tuple(selection)):
        atom.apply(tree)
    for path, changes in edits.items():
        text = tree[path].decode()
        boundary = len(text) + 1
        for start, end, value in sorted(changes, reverse=True):
            if end > boundary or start == boundary:
                raise ValueError(f"Overlapping source edits in {path}")
            text = text[:start] + value + text[end:]
            boundary = start
        tree[path] = text.encode()
    return tree
