"""One stage's verified connection to Hotpot's isolated training hooks."""

from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep


HOOK_TIMEOUT = 60
SHUTDOWN_TIMEOUT = 10


class CandidateHookError(RuntimeError):
    """The candidate could not load or complete a training hook."""


class HookLaunchError(RuntimeError):
    """The stage could not start the isolated hook worker."""


class HookSourceError(RuntimeError):
    """The hook worker read different files from the stage's submitted tree."""


class TrainingWorkspace:
    def __init__(self, endpoint, expected_files):
        self.endpoint = endpoint
        self.expected_files = expected_files
        self.connection = None
        self.stream = None
        self.hooks = None
        self.lock = Lock()

    def _exchange(self, hook, args=()):
        self.connection.sendall(json.dumps({"hook": hook, "args": args}, allow_nan=False).encode() + b"\n")
        state, result = self._read_reply()
        if state == "running":
            # The trusted handler has reached candidate compilation or execution.
            try:
                state, result = self._read_reply()
            except TimeoutError as error:
                raise CandidateHookError(f"HotpotQA candidate timed out during {hook}") from error
        if not state:
            raise CandidateHookError(f"HotpotQA candidate failed during {hook}")
        return result

    def _read_reply(self):
        limit = 16 * 1024 * 1024
        line = self.stream.readline(limit + 1)
        if not line.endswith(b"\n"):
            raise RuntimeError("The HotpotQA hook process did not return a complete response")
        return json.loads(line)

    def _open(self):
        if self.connection is None:
            self.connection = socket.socket(socket.AF_UNIX)
            try:
                self.connection.settimeout(HOOK_TIMEOUT)
                self.connection.connect(str(self.endpoint))
                self.stream = self.connection.makefile("rb")
                self.source = self._exchange("describe")
                if self.source != self.expected_files:
                    raise HookSourceError("HotpotQA hook process loaded a different candidate")
            except (OSError, ValueError, RuntimeError) as error:
                self.close()
                if isinstance(error, HookSourceError):
                    raise
                raise HookLaunchError("HotpotQA could not verify the hook worker's startup") from error
            except BaseException:
                self.close()
                raise

    def call(self, hook, *args):
        with self.lock:
            self._open()
            return self._exchange(hook, args)

    def supports(self, hook):
        with self.lock:
            self._open()
            if self.hooks is None:
                self.hooks = frozenset(self._exchange("available"))
            return hook in self.hooks

    def loaded(self):
        with self.lock:
            self._open()
            return self.source.copy()

    def close(self):
        if self.stream is not None:
            self.stream.close()
        if self.connection is not None:
            self.connection.close()
        self.stream = self.connection = None
        self.hooks = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _stop_worker(process):
    try:
        process.stdin.close()
    finally:
        process.wait(timeout=SHUTDOWN_TIMEOUT)


@contextmanager
def launch_workspace(source, expected_files, *, isolated_command=None):
    """Own the hook socket. The trusted CPU replay can project it into its sandbox."""
    worker = Path(__file__).with_name("candidate_worker.py")
    with TemporaryDirectory(prefix="hp-hook-") as bridge:
        endpoint = Path(bridge) / "hooks.sock"
        command = ([sys.executable, "-IB", str(worker), str(endpoint), str(source)]
                   if isolated_command is None else isolated_command(worker, endpoint, source))
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        except OSError as error:
            raise HookLaunchError("HotpotQA could not start the hook worker") from error
        try:
            deadline = monotonic() + 15
            while process.poll() is None and not endpoint.is_socket() and monotonic() < deadline:
                sleep(.02)
            if process.poll() is not None or not endpoint.is_socket():
                raise HookLaunchError("HotpotQA hook worker did not publish the stage socket")
            with TrainingWorkspace(endpoint, expected_files) as workspace:
                yield workspace
        finally:
            failure = sys.exception()
            try:
                _stop_worker(process)
            except (OSError, subprocess.TimeoutExpired) as error:
                detail = f"HotpotQA hook worker shutdown after closing its control pipe: {error}"
                if failure is None:
                    raise RuntimeError(detail) from error
                failure.add_note(detail)
