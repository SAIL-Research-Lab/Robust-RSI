"""Common transport for a single provider invocation inside an existing isolated worker."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from typing import Callable


@dataclass
class Turn:
    session: str
    decision: dict
    usage: dict
    compacted: bool = False
    usage_scope: str = "turn"
    native_events: list[dict] | None = None


def usage_delta(current, previous):
    """Difference only measured, nondecreasing native counters on this session."""
    if previous is None:
        previous = dict.fromkeys(current, 0)
    return {
        key: value - previous[key]
        for key, value in current.items()
        if type(value) is int
        and type(previous.get(key)) is int
        and 0 <= previous[key] <= value
    }


def decision(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict) or value.get("action") not in {
        "checkout",
        "trial",
        "final",
    }:
        raise ValueError("Expected one JSON research decision")
    return value


class IsolatedProcess:
    """Site supplies a trusted launcher prefix mounting only the session's public workspace and relay."""

    def __init__(self, launcher: list[str]):
        if not launcher or not Path(launcher[0]).is_absolute():
            raise ValueError("An explicit isolated worker launcher is required")
        self.launcher = tuple(launcher)

    def __call__(self, argv: list[str], prompt: str) -> str:
        result = subprocess.run(
            [*self.launcher, *argv],
            input=prompt,
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        return result.stdout


Transport = Callable[[list[str], str], str]


def workspace_transport(
    tool: Path,
    workspace: Path,
    session_home: Path,
    relay_socket: Path,
    *,
    readonly: dict[str, Path],
    environment: dict[str, str],
    check_python: str | None = None,
) -> IsolatedProcess:
    """Mount a persistent per-trajectory home, public source and a credential-free local model socket."""
    workspace = workspace.resolve(strict=True)
    home = session_home.resolve()
    if home.is_relative_to(workspace) or workspace.is_relative_to(home):
        raise ValueError("Provider home and editable tree must be disjoint")
    local_root = os.environ.get("RSI_AGENT_ACTIVITY_ROOT")
    if local_root:
        root = Path(local_root).resolve(strict=True)
        if root.is_relative_to(workspace) or workspace.is_relative_to(root):
            raise ValueError("Activity root and workspace must be disjoint")
        home = root / sha256(os.fsencode(home)).hexdigest()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not relay_socket.is_socket():
        raise ValueError("The trusted model relay must be a Unix socket")
    options = [
        str(tool),
        "--unshare-all",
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
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--bind",
        str(workspace),
        "/work",
        "--bind",
        str(home),
        "/session",
        "--ro-bind",
        str(relay_socket.resolve()),
        "/relay/model",
        "--ro-bind",
        str(Path(__file__).resolve().parent),
        "/opt/r4/robust_rsi/agent/providers",
    ]
    # Identical stdlib self-check interpreter, independent of the native SDK's Python.
    path = environment.get("PATH", "/usr/bin:/bin")
    if check_python is not None:
        if not Path(check_python).is_absolute():
            raise ValueError("Expected a guest interpreter path")
        for name in ("python", "python3"):
            options.extend(("--symlink", check_python, "/opt/rsi-check/bin/" + name))
        path = "/opt/rsi-check/bin:" + path
    for dest, src in readonly.items():
        dst = Path(dest)
        if (
            not dst.is_relative_to("/opt")
            or dst in (Path("/opt"), Path("/opt/r4"))
            or dst.is_relative_to("/opt/r4")
            or dst.is_relative_to("/opt/rsi-check")
            or ".." in dst.parts
        ):
            raise ValueError("Invalid provider installation mount")
        options.extend(("--ro-bind", str(src.resolve(strict=True)), dest))
    for k, v in {
        "PYTHONPATH": "/opt/r4:/opt/dsh",
        "PYTHONDONTWRITEBYTECODE": "1",
        **environment,
        "PATH": path,
        "HOME": "/session",
        "RSI_MODEL_SOCKET": "/relay/model",
    }.items():
        options.extend(("--setenv", k, v))
    transport = IsolatedProcess(
        [
            *options,
            "--chdir",
            "/work",
            "--remount-ro",
            "/",
            "--",
            "/usr/bin/python3",
            "-m",
            "robust_rsi.agent.providers.api",
        ]
    )
    transport.session_home = home
    transport.managed_home = home if local_root else None
    return transport


def model_relay():
    """Bridge the native SDK's loopback URL to its scoped upstream. Secrets stay upstream."""
    from http.client import HTTPConnection
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import os
    import socket
    from threading import Thread

    class Upstream(HTTPConnection):
        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.connect(os.environ["RSI_MODEL_SOCKET"])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if (
                self.path.partition("?")[0]
                not in ("/v1/messages", "/v1/responses", "/v1/chat/completions")
                or not 0 < length <= 16 * 1024**2
            ):
                self.send_error(400)
                return
            upstream = Upstream("localhost")
            try:
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower()
                    in ("content-type", "anthropic-version", "anthropic-beta", "accept")
                }
                upstream.request("POST", self.path, self.rfile.read(length), headers)
                res = upstream.getresponse()
                self.send_response(res.status)
                self.send_header(
                    "Content-Type", res.getheader("Content-Type", "application/json")
                )
                self.end_headers()
                while chunk := res.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                upstream.close()

    server = ThreadingHTTPServer(("127.0.0.1", 18080), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    """Serve the scoped model socket for the lifetime of a native CLI invocation."""
    import sys

    relay = model_relay()
    try:
        return subprocess.run(sys.argv[1:]).returncode
    finally:
        relay.shutdown()
        relay.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
