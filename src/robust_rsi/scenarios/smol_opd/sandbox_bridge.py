"""Reuse the official OpenEnv worker in a rootless namespace for each session."""

from contextlib import ExitStack
import json
import logging
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from weakref import finalize

from data_analysis_env.server import sandbox

UID = 65534
TASKS_ROOT = Path("/tmp/data-analysis-tasks")


def _reap(process):
    if process.poll() is None:
        process.kill()
    process.wait(timeout=10)


class IsolatedSession(sandbox.SandboxSession):
    def __init__(self, *args, tables, homes, bwrap, python, code, deps, **kwargs):
        super().__init__(*args, **kwargs)
        self.tables, self.homes = tables, homes
        self.bwrap, self.python, self.code, self.deps = bwrap, python, code, deps

    def start(self):
        if self._conn is not None:
            return True
        cleanup = ExitStack()
        self._finalizer = finalize(self, cleanup.close)
        try:
            self._home = cleanup.enter_context(TemporaryDirectory(prefix="client-", dir=self.homes))
            source = Path(self._read_dirs[0]).relative_to(TASKS_ROOT)
            if len(source.parts) != 2:
                raise ValueError("Worker requires one split/task directory")
            task = str(TASKS_ROOT / source)
            config = {"home": "/work", "task": task, "mem_limit_mb": self._mem_limit_mb,
                      "file_limit_mb": sandbox.DEFAULT_FILE_LIMIT_MB}
            boot = Path(__file__).with_name("worker_boot.py")
            command = [
                str(self.bwrap), "--unshare-all", "--unshare-user",
                "--uid", str(UID), "--gid", str(UID), "--cap-drop", "ALL", "--new-session", "--die-with-parent",
                "--clearenv", "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/lib64", "/usr/lib64",
                "--ro-bind-try", "/usr/share/zoneinfo", "/usr/share/zoneinfo",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--dir", "/proc", "--dev", "/dev", "--size", "67108864", "--tmpfs", "/tmp",
                "--ro-bind", str(self.python), "/rsi-python", "--ro-bind", str(self.deps), "/rsi-deps",
                "--ro-bind", str(self.code), "/rsi-env", "--ro-bind", str(boot), "/rsi-worker.py",
                "--ro-bind", str(self.tables / source), task, "--bind", self._home, "/work",
                "--remount-ro", "/", "--setenv", "PYTHONPATH", "/rsi-env:/rsi-deps", "--setenv", "LANG", "C.UTF-8",
                "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
                "--setenv", "MKL_NUM_THREADS", "1", "--chdir", "/work",
            ]
            parent, child = socket.socketpair()
            conn = sandbox.Connection(parent.detach())
            cleanup.callback(conn.close)
            with child, boot.with_name("namespace_filter.bpf").open("rb") as policy:
                fd = policy.fileno()
                command.extend(("--seccomp", str(fd), "/rsi-python/bin/python3.12",
                                "-s", "-B", "/rsi-worker.py", json.dumps(config)))
                process = subprocess.Popen(command, stdin=child, stdout=subprocess.DEVNULL, pass_fds=(fd,),
                                           env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
            cleanup.callback(_reap, process)
            self._pid, self._uid = process.pid, UID
            if not conn.poll(sandbox.WORKER_START_TIMEOUT_S):
                raise TimeoutError("Namespace worker startup timed out")
            if json.loads(conn.recv_bytes(1024)) != {"uid": UID, "gid": UID, "socket_filter": True}:
                raise PermissionError("The isolated worker failed its kernel checks")
            if not conn.poll(sandbox.WORKER_START_TIMEOUT_S) or json.loads(conn.recv_bytes(1024)) != {"ready": True}:
                raise ValueError("Official OpenEnv Python worker was not ready")
            self._conn = conn
        except Exception:
            logging.getLogger(__name__).exception("Could not start the isolated OpenEnv worker")
            self.close()
            return False
        return True
