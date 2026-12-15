"""Enter the upstream bounded cell protocol inside a single session namespace."""

import importlib
import json
import os
import socket
import sys


class NoPyArrow:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "pyarrow":
            raise ImportError("pyarrow is not provided to the analysis worker")


def main():
    sys.meta_path.insert(0, NoPyArrow())
    from data_analysis_env.server import sandbox
    from data_analysis_env.server import session  # noqa: F401  (initialize frozen OpenEnv session modules)

    config = json.loads(sys.argv[1])
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise PermissionError("The guest identity is not the unprivileged session user")
    sandbox.set_non_dumpable()
    for name in sandbox.PRELOAD:
        importlib.import_module(name)
    # Disable operations already prohibited by the upstream Python policy at kernel level.
    # Importing the worker modules occurs before protecting the execution process.
    import platform
    arch = platform.machine()
    if arch != "x86_64":
        raise RuntimeError(f"Expected the frozen x86_64 session runtime, got {arch}")
    audit_arch, denied = sandbox._SECCOMP_DENIED[arch]
    sandbox._SECCOMP_DENIED[arch] = (audit_arch, (*denied, 57, 58, 59, 322))
    sandbox.block_sockets()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
            raise PermissionError("The session kernel filter did not deny socket creation")
    except OSError as exc:
        if exc.errno not in (1, 13, 38):
            raise
    control_fd = os.dup(0)
    proof = sandbox.Connection(os.dup(control_fd))
    proof.send_bytes(json.dumps({"uid":os.getuid(), "gid":os.getgid(), "socket_filter":True}).encode())
    proof.close()
    home = config["home"]
    env = {"HOME":home, "PATH":"/rsi-python/bin", "LANG":"C.UTF-8", "TMPDIR":home,
           "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "no_proxy":"*"}
    config.update(uid=None, env=env, roots=sandbox.read_roots([config["task"], home, "/rsi-deps", "/rsi-env"]),
                  block_sockets=False)
    sandbox._worker_main(control_fd, config)


if __name__ == "__main__":
    main()
