"""Build an isolated stage namespace from trusted role mounts and scheduler GPU UUIDs."""

from dataclasses import dataclass
from pathlib import Path
import os
import json
import shutil
import stat
import subprocess
import sys
from uuid import UUID

from robust_rsi.contracts.errors import ErrorCode, RunError


@dataclass(frozen=True)
class Device:
    uuid: str
    node: Path


def leased_devices(
    visible: str,
    count: int,
    *,
    driver=Path("/proc/driver/nvidia/gpus"),
    dev=Path("/dev"),
) -> tuple[Device, ...]:
    if count == 0:
        return ()
    ids = visible.split(",")
    if len(ids) != count or len(set(ids)) != count:
        raise RunError(
            ErrorCode.UNAVAILABLE, "prepare", "GPU lease cardinality mismatch"
        )
    nodes = {}
    for record in driver.glob("*/information"):
        fields = dict(
            (k.strip(), v.strip())
            for k, sep, v in (
                line.partition(":") for line in record.read_text().splitlines()
            )
            if sep
        )
        if fields.get("GPU UUID") in ids:
            minor = int(fields["Device Minor"])
            node = dev / f"nvidia{minor}"
            observed = node.lstat()
            if (
                not stat.S_ISCHR(observed.st_mode)
                or os.minor(observed.st_rdev) != minor
            ):
                raise RunError(
                    ErrorCode.UNAVAILABLE, "prepare", "Invalid kernel device"
                )
            nodes[fields["GPU UUID"]] = node
    if set(nodes) != set(ids):
        raise RunError(ErrorCode.UNAVAILABLE, "prepare", "Assigned GPU unavailable")
    return tuple(Device(key, nodes[key]) for key in ids)


def verify_cuda(torch, devices: tuple[Device, ...]) -> tuple[int, ...]:
    expected = [UUID(d.uuid.removeprefix("GPU-")) for d in devices]
    if torch.cuda.device_count() != len(expected):
        raise RunError(ErrorCode.UNAVAILABLE, "prepare", "Unexpected CUDA visibility")
    for logical, value in enumerate(expected):
        raw = torch.cuda.get_device_properties(logical).uuid
        actual = (
            UUID(bytes=raw)
            if isinstance(raw, bytes)
            else UUID(str(raw).lower().removeprefix("gpu-"))
        )
        if actual != value:
            raise RunError(
                ErrorCode.UNAVAILABLE, "prepare", "CUDA ordinal differs from the lease"
            )
    return tuple(range(len(expected)))


def command(
    tool: Path,
    argv: list[str],
    *,
    readonly: dict[str, Path],
    output: Path,
    devices: tuple[Device, ...],
    environment: dict[str, str],
    output_target="/outputs",
    cwd="/work",
    engine_roots=(),
    candidate_train=True,
) -> list[str]:
    """Build an isolated guest with role mounts and a lease-scoped device view."""
    args = [
        str(tool),
        "--unshare-user",
        "--unshare-net",
        "--unshare-uts",
        "--unshare-ipc",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/dev/shm",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
    ]
    for prefix in engine_roots:
        prefix = Path(prefix)
        if not prefix.is_absolute() or prefix == Path("/") or len(prefix.parts) < 3:
            raise RunError(
                ErrorCode.INVALID_INPUT,
                "sandbox",
                "Expected a dedicated image environment",
            )
        if not prefix.is_relative_to("/usr"):
            args.extend(("--ro-bind", str(prefix), str(prefix)))
    args.extend(("--bind", str(output.resolve(strict=True)), output_target))
    for target, source in readonly.items():
        dest = Path(target)
        if (
            not dest.is_absolute()
            or ".." in dest.parts
            or dest == Path("/")
            or dest.parts[1]
            in {
                "dev",
                "proc",
                "sys",
                "tmp",
                "outputs",
                "bin",
                "lib",
                "lib64",
                "usr",
                "etc",
            }
        ):
            raise RunError(
                ErrorCode.INVALID_INPUT, "sandbox", "Invalid role mount destination"
            )
        args.extend(("--ro-bind", str(source.resolve(strict=True)), target))
    if devices:
        args.extend(("--bind", "/proc", "/proc", "--ro-bind", "/sys", "/sys"))
        nodes = []
        for path in [d.node for d in devices] + [
            p
            for p in (
                Path("/dev/nvidiactl"),
                Path("/dev/nvidia-uvm"),
                Path("/dev/nvidia-uvm-tools"),
            )
            if p.is_char_device()
        ]:
            nodes.append(str(path))
            args.extend(("--dev-bind", str(path), str(path)))
        if candidate_train:
            # The guard installs the original GPU Landlock and seccomp policy before exec.
            guard = Path(__file__).with_name("gpu_guard.py").resolve(strict=True)
            args.extend(("--ro-bind", str(guard), "/rsi-guard.py"))
            readable = [
                "/usr",
                "/sys",
                "/etc/ld.so.cache",
                "/proc/self",
                "/proc/cpuinfo",
                "/proc/meminfo",
                "/proc/stat",
                "/proc/devices",
                "/proc/driver/nvidia",
                "/proc/sys/vm/mmap_min_addr",
                "/proc/sys/vm/overcommit_memory",
                *map(str, engine_roots),
                *readonly,
            ]
            writable = [
                output_target,
                "/tmp",
                "/dev/shm",
                "/dev/null",
                "/dev/random",
                "/dev/urandom",
                "/proc/self/task",
                *nodes,
            ]
            argv = [
                "/usr/bin/python3",
                "-IB",
                "/rsi-guard.py",
                json.dumps((readable, writable)),
                *argv,
            ]
    else:
        args.extend(("--unshare-pid", "--dir", "/proc"))
        for path in ("/proc/cpuinfo", "/proc/meminfo"):
            args.extend(("--ro-bind", path, path))
    for key, value in {
        **environment,
        "CUDA_VISIBLE_DEVICES": ",".join(d.uuid for d in devices),
    }.items():
        args.extend(("--setenv", key, value))
    args.extend(("--chdir", cwd, "--remount-ro", "/", "--", *argv))
    return args


def use_logical_devices(torch):
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    # Keep the original lease across exec so CUDA is re-initialized with the
    # exact mask that inference workers will inherit.
    expected = os.environ.get("RSI_VERIFIED_GPU_LEASE", visible)
    devices = tuple(Device(value, Path("/dev")) for value in expected.split(","))
    logical = ",".join(map(str, verify_cuda(torch, devices)))
    if visible != logical:
        os.environ["RSI_VERIFIED_GPU_LEASE"] = expected
        os.environ["CUDA_VISIBLE_DEVICES"] = logical
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    return devices


def guest_main():
    from . import worker

    if os.environ["CUDA_VISIBLE_DEVICES"]:
        import torch

        use_logical_devices(torch)
    sys.argv[1:] = ["--guest", sys.argv[1]]
    return worker.main()


if __name__ == "__main__":
    raise SystemExit(guest_main())
