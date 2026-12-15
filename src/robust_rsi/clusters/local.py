"""A CPU cluster whose native handles are durable local process receipts."""

import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import Error, SCHEMA_VERSION, Status, from_dict, to_dict


def _finish(path, status, **values):
    # Readers wait for the lifetime lock. An interrupted write has no receipt.
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"schema_version": SCHEMA_VERSION, "status": status, **values}, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


class LocalCluster:
    def __init__(self, config):
        self.runs = Path(config["state"]) / "runs"

    def preflight(self, pool, request, stage):
        count = len(os.sched_getaffinity(0))
        if pool != "local" or stage.gpu or stage.cpu > count or shutil.which("bwrap") is None:
            raise RunError(ErrorCode.UNAVAILABLE, stage.name, "Local CPU or Bubblewrap unavailable")

    def _path(self, native_handle):
        parts = PurePosixPath(native_handle).parts
        if len(parts) != 4 or parts[1] != "stages" or any(p in {"/", ".."} for p in parts):
            raise RunError(ErrorCode.INVALID_INPUT, "result", "Invalid local handle")
        return self.runs.joinpath(*parts)

    def _attempt(self, run_id, name):
        run = self.runs / run_id
        journal = run / "ledger.jsonl"
        row = {}
        if journal.is_file():
            for line in reversed(journal.read_bytes().splitlines(keepends=True)):
                if line.endswith(b"\n") and (value := json.loads(line))["stage"] == name:
                    row = value
                    break
        if handle := row.get("native_handle"):
            return self._path(handle), None
        previous = row.get("retry_after")
        index = int(self._path(previous).stem) + 1 if previous else 1
        return run / "stages" / name / f"{index}.json", previous

    def lookup(self, pool, run_id, stage_name):
        path, _ = self._attempt(run_id, stage_name)
        if path.with_suffix(".alive").is_file() or path.is_file():
            return path.relative_to(self.runs).as_posix()
        return None

    def submit(self, pool, run_id, stage):
        directory = self.runs / run_id / "stages" / stage.name
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".submit.lock").open("ab") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            path, previous = self._attempt(run_id, stage.name)
            handle = path.relative_to(self.runs).as_posix()
            lifetime = path.with_suffix(".alive")
            if lifetime.is_file() or path.is_file():
                return handle
            if previous and self.status(previous) not in (Status.SUCCEEDED, Status.FAILED, Status.CANCELLED):
                raise RunError(ErrorCode.UNAVAILABLE, stage.name, "Predecessor has no confirmed terminal state")
            fd = os.open(lifetime, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    subprocess.Popen(
                        [sys.executable, "-I", "-m", __name__, str(self.runs.parent), handle,
                         str(stage.wall_seconds), str(fd)],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        start_new_session=True, pass_fds=(fd,),
                    )
                except OSError as exc:
                    _finish(path, Status.FAILED, error=to_dict(Error(ErrorCode.EXECUTION_FAILED, stage.name, str(exc))))
            finally:
                os.close(fd)
        return handle

    def _receipt(self, native_handle):
        path = self._path(native_handle)
        lifetime = path.with_suffix(".alive")
        try:
            with lifetime.open("rb") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                raw = path.read_bytes()
        except BlockingIOError:
            return {"status": Status.RUNNING}
        except FileNotFoundError:
            raw = path.read_bytes() if path.is_file() else b""
        if raw.endswith(b"\n"):
            try:
                receipt = json.loads(raw)
                if receipt["status"] in (Status.SUCCEEDED, Status.FAILED, Status.CANCELLED):
                    return receipt
            except (ValueError, KeyError, TypeError):
                pass
        return {"status": Status.FAILED, "error": to_dict(
            Error(ErrorCode.EXECUTION_FAILED, path.parent.name, "Local supervisor exited without a complete receipt"))}

    def status(self, native_handle):
        return Status(self._receipt(native_handle)["status"])

    def result(self, native_handle):
        receipt = self._receipt(native_handle)
        if receipt["status"] == Status.SUCCEEDED:
            return receipt["outputs"]
        if "error" in receipt:
            error = from_dict(Error, receipt["error"])
            raise RunError(error.code, error.stage, error.message)
        raise RunError(ErrorCode.UNAVAILABLE, self._path(native_handle).parent.name, "Local stage is still active")

    def cancel(self, native_handle):
        if self.status(native_handle) == Status.RUNNING:
            self._path(native_handle).with_suffix(".cancel").touch()


def _supervise(state, handle, wall_seconds, lifetime_fd):
    path = LocalCluster({"state": state})._path(handle)
    run_id, _, stage, _ = PurePosixPath(handle).parts
    cancelled = path.with_suffix(".cancel")
    error = None
    pid = None
    try:
        with TemporaryFile() as output, path.with_suffix(".log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-I", "-m", "robust_rsi.runtime.worker", "--state", state,
                 "--run-id", run_id, "--stage", stage],
                stdin=subprocess.DEVNULL, stdout=output, stderr=log, start_new_session=True,
                pass_fds=(lifetime_fd,),
            )
            pid = process.pid
            deadline = monotonic() + wall_seconds
            while process.poll() is None:
                if cancelled.exists() or monotonic() >= deadline:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    code = ErrorCode.CANCELLED if cancelled.exists() else ErrorCode.EXECUTION_FAILED
                    error = Error(code, stage, "Stage cancelled" if code == ErrorCode.CANCELLED else "Stage timed out")
                    break
                try:
                    process.wait(timeout=min(0.5, max(0, deadline - monotonic())))
                except subprocess.TimeoutExpired:
                    continue
            if error is None:
                output.seek(0)
                reply = json.load(output)
                if "error" in reply:
                    error = from_dict(Error, reply["error"])
                elif process.returncode == 0:
                    _finish(path, Status.SUCCEEDED, outputs=reply["outputs"], pid=pid,
                            reloaded_weights_sha256=reply.get("reloaded_weights_sha256"))
                    return
                else:
                    error = Error(ErrorCode.EXECUTION_FAILED, stage, "Node worker exited unsuccessfully")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error = Error(ErrorCode.EXECUTION_FAILED, stage, str(exc))
    terminal = Status.CANCELLED if error.code == ErrorCode.CANCELLED else Status.FAILED
    _finish(path, terminal, error=to_dict(error), pid=pid)


if __name__ == "__main__":
    _supervise(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
