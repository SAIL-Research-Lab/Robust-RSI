"""Apply the qualified filesystem and process restrictions before executing a GPU guest."""

import ctypes
import errno
import json
import os
from pathlib import Path
import sys


def restrict(readonly, writable):
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 1:
        raise RuntimeError("SITE_LANDLOCK_UNAVAILABLE")

    class Rules(ctypes.Structure):
        _fields_ = [("access", ctypes.c_uint64)]

    class Beneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    handled = (1 << min(12 + abi, 15)) - 1
    rules = Rules(handled)
    fd = libc.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock ruleset")
    try:
        for paths, rights in ((readonly, 13), (writable, handled)):
            for path in paths:
                p = Path(path).resolve(strict=True)
                access = rights if p.is_dir() else rights & (1 | 2 | 4 | (1 << 14))
                opened = os.open(p, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = Beneath(access, opened)
                    if libc.syscall(445, fd, 1, ctypes.byref(rule), 0):
                        raise OSError(ctypes.get_errno(), "landlock path " + str(p))
                finally:
                    os.close(opened)
        if libc.prctl(38, 1, 0, 0, 0) or libc.syscall(446, fd, 0):
            raise OSError(ctypes.get_errno(), "landlock restrict")
    finally:
        os.close(fd)
    sec = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = sec.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("SITE_SECCOMP_INIT")
    try:
        # The private network namespace permits local engine IPC.
        names = (
            "truncate",
            "truncate64",
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
            "pidfd_getfd",
            "mount",
            "umount2",
            "setns",
            "unshare",
            "open_by_handle_at",
            "bpf",
            "perf_event_open",
            "kill",
            "tkill",
            "tgkill",
            "pidfd_send_signal",
            "io_uring_setup",
            "rt_sigqueueinfo",
            "rt_tgsigqueueinfo",
        )
        for name in names:
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and sec.seccomp_rule_add(
                ctx, 0x50000 | errno.EPERM, number, 0
            ):
                raise RuntimeError("SITE_SECCOMP_RULE:" + name)
        # CLONE_PARENT can move a child outside the supervisor's descendant
        # tree. clone3's indirect arguments cannot be inspected by seccomp;
        # ENOSYS preserves libc's normal fallback to inspectable clone.
        clone3 = sec.seccomp_syscall_resolve_name(b"clone3")
        if clone3 >= 0 and sec.seccomp_rule_add(ctx, 0x50000 | errno.ENOSYS, clone3, 0):
            raise RuntimeError("SITE_SECCOMP_CLONE3")

        class Comparison(ctypes.Structure):
            _fields_ = [
                ("arg", ctypes.c_uint),
                ("op", ctypes.c_uint),
                ("a", ctypes.c_uint64),
                ("b", ctypes.c_uint64),
            ]

        sec.seccomp_rule_add_array.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.POINTER(Comparison),
        ]
        comparison = Comparison(0, 7, 0x8000, 0x8000)  # MASKED_EQ, CLONE_PARENT
        clone = sec.seccomp_syscall_resolve_name(b"clone")
        if clone < 0 or sec.seccomp_rule_add_array(
            ctx, 0x50000 | errno.EPERM, clone, 1, ctypes.byref(comparison)
        ):
            raise RuntimeError("SITE_SECCOMP_CLONE_PARENT")
        if sec.seccomp_load(ctx):
            raise RuntimeError("SITE_SECCOMP_LOAD")
    finally:
        sec.seccomp_release(ctx)


if __name__ == "__main__":
    readonly, writable = json.loads(sys.argv[1])
    restrict([p for p in readonly if Path(p).exists()], writable)
    os.execv(sys.argv[2], sys.argv[2:])
