"""Resolve image interpreters and the explicit environment shared by runtime and Canary."""

import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


def interpreter(config, operation):
    return config.get("interpreters", {}).get(operation, sys.executable)


def role_settings(config, operation, output_target):
    """Trusted site declarations for one operation, shared by the worker and Canary."""
    profile = config.get("stage_profiles", {}).get(operation, {})
    roots = list(config.get("engine_roots", ()))
    for name in profile.get("readonly_files", ()):
        path = Path(name)
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"Missing read-only engine file for {operation}: {path}")
        roots.append(str(path))
    environment = dict(profile.get("environment", {}))
    if profile.get("disk_tmp"):
        environment["TMPDIR"] = output_target
    return roots, environment


def environment(config, python, *, candidate_train=False):
    # The selected engine may start Python helpers or invoke its own compiler.
    return {
        "PATH": os.pathsep.join(
            [str(Path(python).parent), "/usr/local/bin", "/usr/bin", "/bin"]
        ),
        "HOME": "/tmp",
        "USER": "runner",
        "LOGNAME": "runner",
        "HF_HUB_OFFLINE": "1",
        **(
            {"TRITON_CACHE_MANAGER": __name__ + ":SameDirectoryCacheManager"}
            if candidate_train
            else {}
        ),
        **config.get("engine_environment", {}),
    }


def __getattr__(name):
    # The management host imports this module without the GPU engine installed.
    if name != "SameDirectoryCacheManager":
        raise AttributeError(name)
    from triton.runtime.cache import FileCacheManager

    class SameDirectoryCacheManager(FileCacheManager):
        def put(self, data, filename, binary=True):
            if (
                not filename
                or filename in (".", "..")
                or Path(filename).name != filename
            ):
                raise ValueError("Expected a cache filename")
            target = Path(self._make_path(filename))
            with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                try:
                    tmp.write(data if isinstance(data, bytes) else str(data).encode())
                    tmp.close()
                    os.replace(tmp.name, target)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            return str(target)

    globals()[name] = SameDirectoryCacheManager
    return SameDirectoryCacheManager
