"""Publish on the target filesystem, verify at independent reload, collect after consumers."""

from hashlib import file_digest, sha256
import os
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory

from robust_rsi.contracts.errors import ErrorCode, RunError


def tree_digest(root: Path) -> str:
    if root.is_symlink() or not root.is_dir():
        raise RunError(
            ErrorCode.EVIDENCE_FAILED, "weights", "Expected a weights directory"
        )
    tree = sha256()
    count = 0
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise RunError(
                ErrorCode.EVIDENCE_FAILED,
                "weights",
                "Only regular weight files are supported",
            )
        with path.open("rb") as stream:
            tree.update(path.relative_to(root).as_posix().encode() + b"\0")
            tree.update(file_digest(stream, "sha256").digest())
        count += 1
    if not count:
        raise RunError(ErrorCode.EVIDENCE_FAILED, "weights", "Empty checkpoint")
    return tree.hexdigest()


def publish(staged: Path, destination: Path) -> tuple[Path, str]:
    """The caller owns an unpublished staging tree. Never overwrite a prior export."""
    if destination.exists() or destination.is_symlink():
        raise RunError(
            ErrorCode.EVIDENCE_FAILED, "publish", "Destination already exists"
        )
    if staged.is_symlink() or not staged.is_dir():
        raise RunError(ErrorCode.EVIDENCE_FAILED, "publish", "Missing staged directory")
    if destination.resolve().is_relative_to(staged.resolve()):
        raise RunError(
            ErrorCode.INVALID_INPUT, "publish", "Destination overlaps staging"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if staged.stat().st_dev == destination.parent.stat().st_dev:
        digest = tree_digest(staged)
        staged.rename(destination)
    else:
        with TemporaryDirectory(dir=destination.parent) as scratch:
            pending = Path(scratch) / "weights"
            shutil.copytree(staged, pending, symlinks=True)
            digest = tree_digest(pending)
            pending.rename(destination)
        shutil.rmtree(staged)
    return destination, digest


def verify_reload(weights: Path, expected: str) -> None:
    if tree_digest(weights) != expected:
        raise RunError(
            ErrorCode.EVIDENCE_FAILED,
            "reload",
            "Export differs from the training witness",
        )


def collect(weights: Path, *, managed_root: Path) -> None:
    """Trusted worker calls after all declared consumers release this run's weights."""
    if (
        weights.is_symlink()
        or weights.name != "weights"
        or weights.parent.resolve() != managed_root.resolve()
    ):
        raise RunError(
            ErrorCode.INVALID_INPUT, "gc", "Not the managed weights for this run"
        )
    if weights.exists():
        shutil.rmtree(weights)
    if os.path.lexists(weights):
        raise RunError(ErrorCode.EVIDENCE_FAILED, "gc", "Weights remain after deletion")
