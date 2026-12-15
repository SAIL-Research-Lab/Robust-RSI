"""Run the pinned OpenEnv server on the inference stage's loopback."""

import base64
from contextlib import contextmanager
from functools import partial
import gzip
from hashlib import sha256
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import local
import time
from urllib.request import urlopen

from robust_rsi.contracts.errors import ErrorCode, RunError

from .records import read, write
from .timing import Timings

TOOL_ASSETS = {
    "tool_bwrap": "smol_opd_tool_bwrap",
    "tool_python": "smol_opd_tool_python",
    "tool_code": "smol_opd_tool_code",
    "tool_site": "smol_opd_tool_site",
}


def _stage_tables(panel, tables, tasks):
    tools = read(panel)["openenv_tools"]
    for key, content in tools["objects"].items():
        raw = gzip.decompress(base64.b64decode(content))
        if sha256(raw).hexdigest() != key:
            raise ValueError("Frozen tool input digest mismatch")
        (tables / key).write_bytes(raw)
    by_split = {}
    for row in tools["rows"]:
        split, task_id = row["split"], row["task_id"]
        if split not in ("eval", "test"):
            raise ValueError("Invalid OPD evaluation split")
        folder = tables / split / tasks.safe_task_id(task_id)
        folder.mkdir(parents=True)
        for name, digest in row["files_by_digest"].items():
            if tasks.safe_file_name(name) != name or digest not in tools["objects"]:
                raise ValueError("Invalid frozen table reference")
            (folder / name).hardlink_to(tables / digest)
        fields = ("task_id", "question", "files", "difficulty_tier")
        by_split.setdefault(split, []).append({name: row[name] for name in fields})
    return by_split


def _timed_session(base, timings):
    current = local()

    class TimedSession(base):
        def start(self):
            if self._conn is not None:
                return super().start()
            start = time.perf_counter()
            try:
                return super().start()
            finally:
                elapsed = time.perf_counter() - start
                timings.add("sandbox_startup", elapsed)
                if hasattr(current, "startup"):
                    current.startup += elapsed

        def run(self, code):
            with timings.measure("sandbox_call"):
                current.startup = 0.0
                start = time.perf_counter()
                try:
                    return super().run(code)
                finally:
                    timings.add("sandbox_execution", max(0.0, time.perf_counter() - start - current.startup))
                    del current.startup

    return TimedSession


def _serve(fd, panel, scratch, bwrap, python, code, deps):
    import uvicorn
    from data_analysis_env.server import data_analysis_environment, tasks

    from .sandbox_bridge import IsolatedSession, TASKS_ROOT

    tables, homes = scratch / "tables", scratch / "homes"
    tables.mkdir()
    homes.mkdir()
    by_split = _stage_tables(panel, tables, tasks)

    def fetch(row, split, *args, **kwargs):
        folder = TASKS_ROOT / split / tasks.safe_task_id(row["task_id"])
        return str(folder), [str(folder / name) for name in row["files"]]

    tasks._download_split = by_split.__getitem__
    tasks.fetch_task_files = fetch
    timings = Timings("sandbox_call", "sandbox_startup", "sandbox_execution")
    data_analysis_environment.SandboxSession = partial(
        _timed_session(IsolatedSession, timings), tables=tables, homes=homes, bwrap=bwrap,
        python=python, code=code, deps=deps,
    )
    from data_analysis_env.server.app import app

    # Uvicorn replays SIGTERM after graceful shutdown. Return from that replay
    # so the process can write its final counters before the parent collects them.
    previous = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        with socket.socket(fileno=fd) as listener:
            uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning")).run(sockets=[listener])
    finally:
        signal.signal(signal.SIGTERM, previous)
        write(scratch / "sandbox-timing.json", timings.snapshot())


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def tool_service(ctx, predictions, *, timing=None):
    predictions.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".opd-openenv-", dir=predictions.parent) as scratch:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            url = f"http://127.0.0.1:{listener.getsockname()[1]}"
            fd = listener.fileno()
            command = [sys.executable, "-IB", "-m", __name__, str(fd), str(ctx.inputs["tasks"]), scratch,
                       *(str(ctx.inputs[role]) for role in TOOL_ASSETS)]
            transport_env = os.environ | {
                "CUDA_VISIBLE_DEVICES": "", "MAX_CONCURRENT_ENVS": "128",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            }
            process = subprocess.Popen(command, pass_fds=(fd,), env=transport_env, stdout=sys.stderr)
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise RunError(ErrorCode.EXECUTION_FAILED, ctx.stage.name, "Local OPD tool service did not become ready")
            yield url
        finally:
            _stop(process)
            if timing is not None:
                try:
                    timing.update(read(Path(scratch) / "sandbox-timing.json"))
                except (OSError, ValueError):
                    # A forced stop can prevent a complete snapshot. Keep that
                    # distinct from an observed panel with zero tool calls.
                    timing["status"] = "unavailable"
                else:
                    timing["status"] = "recorded"


if __name__ == "__main__":
    fd, *paths = sys.argv[1:]
    _serve(int(fd), *map(Path, paths))
