"""Hotpot RPC inside the runtime's isolated CPU workspace role."""

from hashlib import sha256
import json
import os
import selectors
from pathlib import Path
from socketserver import ForkingUnixStreamServer, StreamRequestHandler
from threading import Thread
from types import ModuleType
import sys
import traceback


HOOKS = {
    "prompt": ("training_prompts",),
    "reward": ("training_reward", "exact", "found"),
    "advantage": ("advantages_for_rollouts",),
    "rollouts": ("trainable_rollouts", "attach_advantages"),
    "train_input": ("training_masks",),
}
EDITABLE = tuple(f"{name}.py" for name in HOOKS)
OPTIONAL = {"train_input": ("loss_denominator", "policy_loss_inputs")}


def training_hooks(sources):
    compiled = {name: compile(payload, str(path), "exec") for name, (path, payload) in sources.items()}
    functions = {}
    for name, code in compiled.items():
        module = ModuleType(f"hotpot_candidate_{name}")
        module.__file__ = code.co_filename
        sys.modules[module.__name__] = module
        exec(code, module.__dict__)
        functions.update((hook, getattr(module, hook)) for hook in HOOKS[name])
        functions.update((hook, getattr(module, hook)) for hook in OPTIONAL.get(name, ()) if hasattr(module, hook))
    return functions


def ready_until_parent_exits(source):
    # The training parent closes the same control pipe for the listener and all clients.
    with selectors.SelectSelector() as waiting:
        waiting.register(source, selectors.EVENT_READ)
        waiting.register(sys.stdin, selectors.EVENT_READ)
        while not any(key.fileobj is sys.stdin for key, _ in waiting.select()):
            yield


class Handler(StreamRequestHandler):
    def handle(self):
        # The listener forks before starting a thread. Each connection must still
        # exit on EOF while inside a hook or blocked on an incomplete request.
        def exit_on_control_eof():
            os.read(sys.stdin.fileno(), 1)
            os._exit(0)

        Thread(target=exit_on_control_eof, daemon=True).start()
        hooks = None
        try:
            while True:
                line = self.rfile.readline()
                if not line:
                    return
                request = json.loads(line)
                hook, args = request["hook"], request["args"]
                if hook == "describe":
                    # The foreground server measures the bytes before any candidate code runs.
                    self.reply(True, self.server.files)
                    continue
                self.reply("running", None)
                if hooks is None:
                    hooks = training_hooks(self.server.sources)
                result = sorted(hooks) if hook == "available" else hooks[hook](*args)
                self.reply(True, result)
        except (Exception, SystemExit):
            traceback.print_exc()
            self.reply(False, None)

    def reply(self, ok, result):
        self.wfile.write(json.dumps([ok, result], allow_nan=False).encode() + b"\n")


def serve(endpoint, workspace):
    paths = {name: Path(workspace) / f"{name}.py" for name in HOOKS}
    sources = {name: (path, path.read_bytes()) for name, path in paths.items()}
    with ForkingUnixStreamServer(str(endpoint), Handler) as server:
        server.sources = sources
        server.files = {path.name: sha256(payload).hexdigest() for path, payload in sources.values()}
        for _ in ready_until_parent_exits(server):
            server.handle_request()
            server.service_actions()


if __name__ == "__main__":
    serve(*sys.argv[1:])
