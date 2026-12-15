"""Scenario-neutral registration, dispatch and restart of a stage graph."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter
from importlib.metadata import entry_points
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from threading import Lock
from time import monotonic, sleep
import traceback

from robust_rsi.clusters.base import CLUSTERS
from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.inference import PAIRED
from robust_rsi.contracts.models import Error, SCHEMA_VERSION, Stage, Status, from_dict, to_dict
from robust_rsi.runtime.base import RUNTIMES
from .evidence import bind_compute, materialize, read_result, stage_evidence
from .ledger import Ledger, atomic, candidate_sha256, capture, identifier, lock, read
from .paired import coalesce, predecessors_ready

_TERMINAL = {Status.SUCCEEDED, Status.FAILED, Status.CANCELLED}
_RETRYABLE = {ErrorCode.EXECUTION_FAILED, ErrorCode.EVIDENCE_FAILED}
_OPERATIONS = {"train", "infer", "score", "probe", "gc"}
_REQUEST = ("scenario", "candidate_dir", "candidate_sha256", "seed", "run_mode", "eval_slice")
_DISPATCH_WORKERS = 4
_CHECK_INTERVAL = 1.0
_WAKE_INTERVAL = 0.2
_QUERIES_PER_SECOND = 32


def _invalid(message, stage="preflight"):
    return RunError(ErrorCode.INVALID_INPUT, stage, message)


def _relative(value):
    path = PurePosixPath(value)
    return bool(path.parts) and not path.is_absolute() and ".." not in path.parts and path.as_posix() == value


def _submission(request):
    identifier(request.scenario, "scenario")
    if (not isinstance(request.candidate_sha256, str)
            or re.fullmatch("[0-9a-f]{64}", request.candidate_sha256) is None or type(request.seed) is not int
            or request.run_mode not in {"screen", "calibrate", "v0", "agent_round", "agent_final"}
            or request.eval_slice not in {"calibration_slice", "full"}):
        raise _invalid("Invalid submission fields")
    return replace(request, candidate_dir=request.candidate_dir.resolve())


def load_site(path: Path):
    site = read(path)
    if type(site.get("schema_version")) is not int or site["schema_version"] != SCHEMA_VERSION:
        raise _invalid("Expected a v2 site")
    state = (path.resolve().parent / site["state"]).resolve()
    cluster = dict(site["cluster"])
    runtime = dict(site["runtime"])
    runtime["assets"] = {name: str((path.resolve().parent / value).resolve())
                         for name, value in runtime.get("assets", {}).items()}
    compute = site.get("compute")
    if compute is not None:
        if not isinstance(compute, dict) or not isinstance(compute.get("healthy_references"), str):
            raise _invalid("Expected a path to the frozen healthy references")
        compute = compute | {
            "healthy_references": str((path.resolve().parent / compute["healthy_references"]).resolve()),
        }
    return state, {"cluster": cluster, "runtime": runtime, "compute": compute}


def _cluster(state, site):
    config = dict(site["cluster"])
    name = config.pop("name")
    factory = CLUSTERS.get(name)
    if factory is None:
        entries = entry_points(group="robust_rsi.clusters", name=name)
        if len(entries) != 1:
            raise RunError(ErrorCode.UNAVAILABLE, "preflight", f"No installed cluster {name!r}")
        (entry,) = entries
        factory = entry.load()
    return factory({**config, "state": str(state)})


def _plan(request, site):
    plugins = entry_points(group="robust_rsi.scenarios", name=request.scenario)
    if len(plugins) != 1:
        raise _invalid(f"Expected one installed scenario named {request.scenario!r}, found {len(plugins)}")
    (entry,) = plugins
    try:
        plugin = entry.load()()
    except RunError:
        raise
    except Exception as exc:
        raise RunError(ErrorCode.UNAVAILABLE, "preflight", f"Cannot load scenario {request.scenario!r}") from exc
    planned = plugin.plan(request)
    stages = {identifier(stage.name, "stage name"): stage for stage in planned}
    if not stages or len(stages) != len(planned):
        raise _invalid("Expected distinct stages")
    assets = site["runtime"].get("assets", {})
    published = {}
    for stage in stages.values():
        if (stage.operation not in _OPERATIONS or any(dep not in stages for dep in stage.depends_on)
                or type(stage.cpu) is not int or stage.cpu < 1 or type(stage.gpu) is not int or stage.gpu < 0
                or type(stage.ram_bytes) is not int or stage.ram_bytes < 0
                or type(stage.wall_seconds) is not int or stage.wall_seconds < 1):
            raise _invalid("Invalid stage resources or dependencies", stage.name)
        if stage.operation in {"infer", "score"} and stage.panel not in {"dev", "heldout", "score"}:
            raise _invalid("A panel is required", stage.name)
        for role in (*stage.inputs, *stage.outputs):
            identifier(role, "stage role")
        for output in stage.outputs.values():
            if (not _relative(output) or output in published or output in assets
                    or PurePosixPath(output).parts[0] in {"workspace", "stages", "request.json",
                                                          "result.json", "ledger.jsonl", "EXPERIMENT_NOTE.md",
                                                          "diff.patch"} or output.startswith(".")):
                raise _invalid("Invalid or conflicting stage output", stage.name)
            published[output] = stage.name
    try:
        ordered = list(TopologicalSorter({name: s.depends_on for name, s in stages.items()}).static_order())
    except CycleError as exc:
        raise _invalid("Stage graph contains a cycle") from exc
    ancestors = {}
    for name in ordered:
        stage = stages[name]
        ancestors[name] = set(stage.depends_on).union(*(ancestors[dep] for dep in stage.depends_on))
        for source in stage.inputs.values():
            if source in assets:
                if not Path(assets[source]).exists():
                    raise RunError(ErrorCode.UNAVAILABLE, name, f"Asset {source!r} is missing")
            elif source == "workspace" or _relative(source) and source.startswith("workspace/"):
                if stage.operation not in {"train", "probe"}:
                    raise _invalid("Candidate source belongs to train or probe", name)
            elif published.get(source) not in ancestors[name]:
                raise _invalid("Input must reference an asset or dependency output", name)
        if stage.operation == "gc":
            weights = stage.inputs.get("weights")
            if weights is None or weights not in published:
                raise _invalid("GC must name the registered weights output", name)
            consumers = {other.name for other in stages.values() if other is not stage and weights in other.inputs.values()}
            if not consumers <= ancestors[name]:
                raise _invalid("GC must wait for every weight consumer", name)
    # Freeze calibrated site reservations in the plan, so preflight, retries and the
    # native task all report the same amount. Incremental tmpfs writes remain separate.
    ram = site.get("cluster", {}).get("process_ram_bytes", {})
    if not isinstance(ram, dict) or any(type(v) is not int or v <= 0 for v in ram.values()):
        raise _invalid("Expected positive integer byte counts in process_ram_bytes")
    resolved = [replace(s, ram_bytes=ram.get(s.name, ram.get(s.operation, s.ram_bytes)))
                for s in (stages[name] for name in ordered)]
    return coalesce(resolved, plugin, request, site)


class Runner:
    def __init__(self, state: Path):
        self.state = state.resolve()
        self.ledger = Ledger(self.state)
        self._start_lock = self.state / ".dispatch.lock"
        self._query_lock = Lock()
        self._next_query = 0.0

    def preflight(self, request, pool, site, *, files=None):
        request = _submission(request)
        site = bind_compute(request, site)
        files = capture(request.candidate_dir) if files is None else files
        if candidate_sha256(files) != request.candidate_sha256:
            raise _invalid("Candidate tree does not match candidate_sha256")
        stages = _plan(request, site)
        runtime = site["runtime"]["name"]
        if runtime not in RUNTIMES and len(entry_points(group="robust_rsi.runtimes", name=runtime)) != 1:
            raise RunError(ErrorCode.UNAVAILABLE, "preflight", f"No installed runtime {runtime!r}")
        backend = _cluster(self.state, site)
        for stage in stages:
            backend.preflight(pool, request, stage)
        return stages

    def accept(self, request, pool, site, *, run_id=None, files=None, **lineage):
        request = _submission(request)
        site = bind_compute(request, site)
        if run_id is not None and (self.ledger.path(run_id) / "request.json").is_file():
            old = self.ledger.request(run_id)
            current = to_dict(request)
            if any(old[key] != current[key] for key in _REQUEST) or old["pool"] != pool or old["site"] != site:
                raise _invalid("run_id is bound to another request", "submit")
            for key in ("parent_run_id", "reused_from"):
                if old.get(key) != lineage.get(key):
                    raise _invalid("run_id is bound to another lineage", "submit")
            note = lineage.get("note")
            if note is not None and (self.ledger.path(run_id) / "EXPERIMENT_NOTE.md").read_bytes() != note:
                raise _invalid("run_id is bound to another decision note", "submit")
            return run_id
        files = capture(request.candidate_dir) if files is None else files
        stages = self.preflight(request, pool, site, files=files) if not lineage.get("reused_from") else []
        if not stages and candidate_sha256(files) != request.candidate_sha256:
            raise _invalid("Candidate tree does not match candidate_sha256")
        return self.ledger.accept(request, pool, site, stages, files, run_id=run_id, **lineage)

    def result(self, run_id):
        try:
            return read_result(self.ledger, run_id)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RunError(ErrorCode.EVIDENCE_FAILED, "result", "Run evidence could not be read") from exc

    def _spawn(self):
        # A surviving child holds the same file description across CLI calls.
        try:
            with lock(self.state / ".coordinator.lock", blocking=False) as lease:
                with (self.state / "coordinator.log").open("ab") as log:
                    subprocess.Popen(
                        [sys.executable, "-I", "-m", "robust_rsi.core.runner", str(self.state), str(lease)],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                        start_new_session=True, pass_fds=(lease,),
                    )
        except BlockingIOError:
            return
        except OSError as exc:
            raise RunError(ErrorCode.UNAVAILABLE, "submit", "Registered work awaits the coordinator") from exc

    def start(self, run_id):
        request = self.ledger.request(run_id)
        if request.get("reused_from"):
            return
        with lock(self._start_lock):
            result = self.result(run_id)
            stopped = (self.ledger.path(run_id) / ".cancel").exists()
            if result.status in _TERMINAL and not (stopped and result.status == Status.FAILED):
                return
            self.ledger.enqueue(run_id)
            self._spawn()

    def resume(self):
        """Restart coordination for registered work on this state."""
        with lock(self._start_lock):
            self._spawn()

    def submit(self, request, pool, site, *, run_id=None):
        accepted = self.accept(request, pool, site, run_id=run_id)
        self.start(accepted)
        return self.result(accepted)

    def cancel(self, run_id):
        self.ledger.request(run_id)
        run = self.ledger.path(run_id)
        with lock(run / ".drive.lock"):
            request = self.ledger.request(run_id)
            if request.get("reused_from") or self.result(run_id).status in {Status.SUCCEEDED, Status.CANCELLED}:
                return
            atomic(run / ".cancel", {"schema_version": SCHEMA_VERSION})
        self.start(run_id)

    def retry_stage(self, run_id, name):
        """Resume one failed native stage, retaining its predecessor in the ledger."""
        self.ledger.request(run_id)
        run = self.ledger.path(run_id)
        with lock(run / ".drive.lock"):
            request = self.ledger.request(run_id)
            stages = {row["name"]: from_dict(Stage, row) for row in request["stages"]}
            current, _ = _stage_states(stages, self.ledger.events(run_id))
            row = current.get(name, {})
            if not _retryable(row):
                raise _invalid("Only a terminal technical failure can be retried", "retry")
            stage = stages[name]
            if (run / ".cancel").exists() and stage.operation != "gc":
                raise _invalid("Run was explicitly cancelled", "retry")
            if stage.operation != "gc" and not predecessors_ready(run, request, stage, stages, current):
                raise RunError(ErrorCode.UNAVAILABLE, name, "A required predecessor has no completed output")
            if any(other.operation == "gc" and other.inputs["weights"] in stage.inputs.values()
                   and other.name in current for other in stages.values() if other is not stage):
                raise RunError(ErrorCode.UNAVAILABLE, name, "Weight collection has already been admitted")
            if stage.operation == "train" and any(
                other.operation == "gc" and other.inputs["weights"] == stage.outputs.get("weights")
                and other.name in current and current[other.name]["status"] not in _TERMINAL
                for other in stages.values()
            ):
                raise RunError(ErrorCode.UNAVAILABLE, name, "Previous collection has not reached a terminal state")
            # The backend owns node-local mounts. A management host cannot use
            # Path.exists() to check a GPU node's weights before resubmission.
            self.ledger.enqueue(run_id)
            event = self.ledger.append(run_id, name, Status.QUEUED, retry_after=row["native_handle"])
            _apply_stage_event(stages, current, {}, event)
            materialize(self.ledger, run_id, request, stages, current, Status.QUEUED)
        self.start(run_id)

    def _query(self, action, *args):
        with self._query_lock:
            delay = self._next_query - monotonic()
            if delay > 0:
                sleep(delay)
            self._next_query = monotonic() + 1 / _QUERIES_PER_SECOND
        return action(*args)

    def _stage(self, run_id, stage, backend, pool, old, cancel=False):
        if old is None:
            old = self.ledger.append(run_id, stage.name, Status.QUEUED)
        handle = old["native_handle"]
        retry_after = old.get("retry_after")
        cancel_sent = old.get("cancel_sent", False)
        status = old["status"]
        error = None
        reloaded = None
        try:
            if handle is None:
                found = self._query(backend.lookup, pool, run_id, stage.name)
                if found is None or found == retry_after:
                    if cancel:
                        raise RunError(ErrorCode.CANCELLED, stage.name, "Stage cancelled before registration")
                    # Lookup confirmed no current attempt. The backend derives
                    # the same identity from the ledger on every replay.
                    handle = backend.submit(pool, run_id, stage)
                    return self.ledger.append(run_id, stage.name, Status.QUEUED, native_handle=handle)
                handle = found
            status = self._query(backend.status, handle)
            if status in _TERMINAL:
                outputs = self._query(backend.result, handle)
                if status == Status.CANCELLED:
                    raise RunError(ErrorCode.CANCELLED, stage.name, "Native stage cancelled")
                if status != Status.SUCCEEDED or outputs != stage.outputs:
                    raise RunError(ErrorCode.EVIDENCE_FAILED, stage.name, "Stage outputs differ from the plan")
                run = self.ledger.path(run_id)
                stage_evidence(run, stage)
                if stage.operation in {"infer", PAIRED}:
                    witness = read(run / stage.inputs["witness"])
                    reloaded = witness["weights_sha256"]
            elif cancel and not cancel_sent:
                backend.cancel(handle)
                cancel_sent = True
        except RunError as exc:
            if exc.code in {ErrorCode.SUBMIT_UNKNOWN, ErrorCode.UNAVAILABLE} or (
                handle is not None and status not in _TERMINAL
            ):
                status = Status.RECONCILING
            else:
                status = Status.CANCELLED if exc.code == ErrorCode.CANCELLED else Status.FAILED
            error = Error(exc.code, exc.stage, exc.message)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if handle is None or status in _TERMINAL:
                status = Status.FAILED
            else:
                status = Status.RECONCILING
            error = Error(ErrorCode.EVIDENCE_FAILED, stage.name, str(exc))

        wire = to_dict(error) if error is not None else None
        if (old["status"], old["native_handle"], old["error"], old.get("cancel_sent", False)) == (
                status, handle, wire, cancel_sent):
            return old
        detail = {}
        if retry_after is not None and handle is None:
            detail["retry_after"] = retry_after
        if cancel_sent:
            detail["cancel_sent"] = True
        if reloaded is not None:
            detail["reloaded_weights_sha256"] = reloaded
        return self.ledger.append(run_id, stage.name, status, native_handle=handle, error=error, **detail)

    def _advance(self, run_id):
        run = self.ledger.path(run_id)
        with lock(run / ".drive.lock"):
            if self._step(run_id, run):
                return True
            self.ledger.dequeue(run_id)
            return False

    def _step(self, run_id, run):
        request = self.ledger.request(run_id)
        if request.get("reused_from"):
            return False
        stages = {row["name"]: from_dict(Stage, row) for row in request["stages"]}
        current, prior_collection = _stage_states(stages, self.ledger.events(run_id))
        backend = _cluster(self.state, request["site"])
        cancelled = (run / ".cancel").is_file()
        changed = False
        for name, stage in stages.items():
            row = current.get(name)
            if stage.operation == "gc" or row and row["status"] in _TERMINAL:
                continue
            if row is not None or not cancelled and predecessors_ready(run, request, stage, stages, current):
                current[name] = self._stage(run_id, stage, backend, request["pool"], row, cancel=cancelled)
                changed |= current[name] is not row

        blocked = _blocked(stages, current)
        for name, stage in stages.items():
            if stage.operation != "gc":
                continue
            row = current.get(name)
            if row and row["status"] in _TERMINAL:
                continue
            if row is not None or _may_collect(stage, stages, current, blocked, cancelled):
                if row is None and name in prior_collection:
                    row = self.ledger.append(run_id, name, Status.QUEUED, retry_after=prior_collection[name])
                current[name] = self._stage(run_id, stage, backend, request["pool"], row)
                changed |= current[name] is not row or name in prior_collection

        active = [row["status"] for row in current.values() if row["status"] not in _TERMINAL]
        failed = next((row for row in current.values() if row["status"] in {Status.FAILED, Status.CANCELLED}), None)
        error = None
        if active:
            if Status.RECONCILING in active:
                status = Status.RECONCILING
            elif Status.RUNNING in active or any(row["status"] in _TERMINAL for row in current.values()):
                status = Status.RUNNING
            else:
                status = Status.QUEUED
        elif cancelled:
            status, error = Status.CANCELLED, Error(ErrorCode.CANCELLED, "run", "Run cancelled")
        elif failed:
            status, error = failed["status"], from_dict(Error, failed["error"])
        else:
            status = Status.SUCCEEDED
        prior = read(run / "result.json")
        if changed or prior["status"] != status:
            materialize(self.ledger, run_id, request, stages, current, status, error)
        return bool(active)

    def _recover(self):
        if not self.ledger.runs.is_dir():
            return
        for run in self.ledger.runs.iterdir():
            if not (run / "request.json").is_file() or run.name.startswith("."):
                continue
            try:
                result = self.result(run.name)
                stopped = (run / ".cancel").exists()
                if not result.reused_from and (result.status not in _TERMINAL or
                                               stopped and result.status == Status.FAILED):
                    self.ledger.enqueue(run.name)
            except RunError:
                traceback.print_exc()

    def _coordinate(self, lease):
        self._recover()
        next_check = {}
        in_flight = {}
        with ThreadPoolExecutor(max_workers=_DISPATCH_WORKERS) as workers:
            while True:
                for run_id, future in list(in_flight.items()):
                    if not future.done():
                        continue
                    del in_flight[run_id]
                    try:
                        needs_check = future.result()
                    except Exception:
                        traceback.print_exc()
                        needs_check = True
                    if needs_check:
                        next_check[run_id] = monotonic() + _CHECK_INTERVAL
                    else:
                        next_check.pop(run_id, None)

                pending = self.ledger.queued()
                now = monotonic()
                for run_id in pending:
                    next_check.setdefault(run_id, now)
                # A large set of paused native tasks must not poll ahead of
                # every new arrival on each pass. Service the oldest due work.
                for run_id in sorted(pending, key=next_check.__getitem__):
                    if len(in_flight) >= _DISPATCH_WORKERS:
                        break
                    if run_id not in in_flight and next_check[run_id] <= now:
                        in_flight[run_id] = workers.submit(self._advance, run_id)
                if in_flight:
                    wait(in_flight.values(), timeout=_WAKE_INTERVAL, return_when=FIRST_COMPLETED)
                elif pending:
                    sleep(_WAKE_INTERVAL)
                else:
                    with lock(self._start_lock):
                        if not self.ledger.queued():
                            # The last worker and a new submission share this
                            # handoff lock, so no arrival loses its wakeup.
                            os.close(lease)
                            return


def _retryable(row):
    return row.get("status") == Status.FAILED and row["error"]["code"] in _RETRYABLE


def _apply_stage_event(stages, current, prior_collection, row):
    name = row["stage"]
    stage = stages[name]
    if (stage.operation == "train" and row["status"] == Status.QUEUED and "retry_after" in row
            and (weights := stage.outputs.get("weights")) is not None):
        # A train retry starts a new weight lifetime. Recover this reset from
        # its single durable event, including after a coordinator restart.
        for other in stages.values():
            if other.operation == "gc" and other.inputs["weights"] == weights:
                previous = current.pop(other.name, None)
                if previous is not None:
                    prior_collection[other.name] = previous["native_handle"]
    current[name] = row
    prior_collection.pop(name, None)


def _stage_states(stages, rows):
    current, prior_collection = {}, {}
    for row in rows:
        _apply_stage_event(stages, current, prior_collection, row)
    return current, prior_collection


def _blocked(stages, current):
    blocked = set()
    for name, stage in stages.items():
        row = current.get(name, {})
        if (row.get("status") in {Status.FAILED, Status.CANCELLED} and not _retryable(row)
                or blocked.intersection(stage.depends_on)):
            blocked.add(name)
    return blocked


def _may_collect(stage, stages, current, blocked, cancelled):
    if cancelled:
        return all(row["status"] in _TERMINAL for name, row in current.items() if stages[name].operation != "gc")
    weights = stage.inputs["weights"]
    producer = next(other.name for other in stages.values() if weights in other.outputs.values())
    if current.get(producer, {}).get("status") in {Status.FAILED, Status.CANCELLED}:
        # A terminal producer has no admitted checkpoint. A cleanup can
        # discard partial weights once all of its consumers are quiescent.
        return all(current.get(other.name, {}).get("status") in _TERMINAL | {None}
                   for other in stages.values() if other.operation != "gc" and weights in other.inputs.values())
    for name, other in stages.items():
        if other.operation != "gc" and (weights in other.inputs.values() or weights in other.outputs.values()):
            status = current.get(name, {}).get("status")
            if status != Status.SUCCEEDED and (name not in blocked or status not in _TERMINAL | {None}):
                return False
    # The explicit dependencies may include CPU scoring from stored predictions.
    # A terminal failure there does not hold a lease on the weights.
    return all(dep in blocked or current.get(dep, {}).get("status") in _TERMINAL for dep in stage.depends_on)


if __name__ == "__main__":
    runner = Runner(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        runner._coordinate(int(sys.argv[2]))
    else:
        runner.resume()
