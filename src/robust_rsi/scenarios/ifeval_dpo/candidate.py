"""Load the workspace mounted by the trusted training or probe process."""

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module, util
from pathlib import Path
import sys
from types import SimpleNamespace

REQUIRED_SOURCE_FILES = ("__init__.py", "dataset.py", "loss.py", "projection.py", "train.py")
_MODULE = "_rsi_dpo_candidate"


@contextmanager
def training_workspace(source: Path):
    source = source.resolve(strict=True)
    spec = util.spec_from_file_location(_MODULE, source / "__init__.py", submodule_search_locations=[str(source)])
    package = util.module_from_spec(spec)
    sys.modules[_MODULE] = package

    def is_candidate(name):
        return name == _MODULE or name.startswith(_MODULE + ".")

    def loaded():
        result = {}
        for name, module in list(sys.modules.items()):
            if is_candidate(name) and getattr(module, "__file__", None):
                path = Path(module.__file__).resolve(strict=True)
                relative = path.relative_to(source).as_posix()
                result[relative] = sha256(path.read_bytes()).hexdigest()
        return result

    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(package)
        yield SimpleNamespace(loaded=loaded, **{name: import_module(f"{_MODULE}.{name}")
                                                for name in ("dataset", "loss", "train")})
    finally:
        sys.dont_write_bytecode = previous
        for name in list(sys.modules):
            if is_candidate(name):
                del sys.modules[name]
