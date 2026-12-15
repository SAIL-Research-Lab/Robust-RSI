"""Own the native training environment tree in a signal-restricted stage."""

import asyncio
import multiprocessing as mp
import os
from threading import Thread
from time import monotonic
from types import SimpleNamespace


_SPAWN = mp.get_context("spawn")
_STOP_SECONDS = 15


class _EnvWorkerProcess(_SPAWN.Process):
    def start(self):
        reader, writer = _SPAWN.Pipe(duplex=False)
        self.control = reader
        try:
            super().start()
        except BaseException:
            writer.close()
            raise
        finally:
            reader.close()
        self.control = writer

    def run(self):
        def exit_on_parent_close():
            os.read(self.control.fileno(), 1)
            os._exit(0)

        # Start before loading the environment so startup cancellation works too.
        Thread(target=exit_on_parent_close, daemon=True).start()
        super().run()

    def terminate(self):
        self.control.close()

    kill = terminate


def _run_server(control, env_path, log_queue, log_prefix, env_id, env_args, extra_env_kwargs, options):
    from surogate.grpo.orchestrator import vf_utils
    from surogate.grpo.tool_client import install_tool_token_client
    from verifiers.serve.server import env_router
    from verifiers.utils.thread_utils import install_default_executor
    import sys

    class StageEnvServer(vf_utils.ZMQEnvServer):
        async def run(self):
            install_default_executor()
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            fd = control.fileno()

            def stop_on_eof():
                loop.remove_reader(fd)
                stop.set()

            loop.add_reader(fd, stop_on_eof)
            try:
                await self.serve(stop_event=stop)
            finally:
                loop.remove_reader(fd)
                try:
                    await self.router.close()
                finally:
                    await self.close()

    # Keep the pinned Verifiers router, including retries, request routing and
    # reaping. In this dedicated server only, its worker process uses pipe EOF
    # for both replacement and shutdown, including workers already in a rollout.
    worker_context = SimpleNamespace(Process=_EnvWorkerProcess)
    env_router.mp = SimpleNamespace(get_context=lambda method: worker_context)
    install_tool_token_client()
    if env_path:
        sys.path.insert(0, env_path)
    if log_queue is not None:
        vf_utils._install_subprocess_log_forwarding(log_queue, log_prefix)
    with control:
        StageEnvServer.run_server(env_id, env_args, extra_env_kwargs, console_logging=False, **options)


def start_environment_server(env_id, env_args, extra_env_kwargs, *, env_path=None, log_queue=None, log_prefix=None,
                             **options):
    from verifiers.utils.serve_utils import get_free_port

    address = f"tcp://127.0.0.1:{get_free_port()}"
    reader, writer = _SPAWN.Pipe(duplex=False)
    process = _SPAWN.Process(target=_run_server, args=(
        reader, env_path, log_queue, log_prefix, env_id, env_args, extra_env_kwargs, options | {"address": address},
    ))
    try:
        process.start()
    except BaseException:
        writer.close()
        raise
    finally:
        reader.close()
    return address, (process, writer)


def stop_environment_servers(servers):
    for _, control in servers:
        control.close()
    deadline = monotonic() + _STOP_SECONDS
    failed = []
    for process, _ in servers:
        process.join(timeout=max(0, deadline - monotonic()))
        code = process.exitcode
        if code != 0:
            failed.append((process.pid, code))
        if code is not None:
            process.close()
    if failed:
        raise RuntimeError(f"HotpotQA environment server shutdown failed (pid, exit code): {failed}")
