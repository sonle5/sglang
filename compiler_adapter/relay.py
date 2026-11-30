"""Several tokenizer workers: the owner election and the relay to it."""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

from . import compat
from .channel import _RpcWorker, read_forward_progress
from .constants import (
    HTTP_APP_PATH,
    HTTP_APP_PATH_ENV,
    OWNER_SCHEMA,
    PROGRESS_GATE_TIMEOUT_S,
    RELAY_POLL_SLICE_S,
    RELAY_RECEIVE_MARGIN_S,
    RELAY_SEND_TIMEOUT_S,
    REPLY_TIMEOUT_S,
    ROUTE,
    _DEFAULT_HTTP_APP_PATH,
    _TOKENIZER_WORKER_INIT_TARGET,
)
from .errors import ControlDeliveryError, Refused
from .records import _write_record


def route_multi_tokenizer_workers_through_the_plugin_loader() -> str:
    """Make the spawned HTTP workers load plugins before the app they serve.

    With more than one tokenizer worker, ``_setup_and_run_http_server`` does
    not serve the live ``app`` object. It passes the server the import string
    in ``SGLANG_HTTP_SERVER_APP_PATH`` with ``workers=tokenizer_worker_num``,
    and uvicorn's supervisor spawns each worker through
    ``multiprocessing.get_context("spawn")`` -- a fresh interpreter that
    re-imports the app module, as the engine's own comment on that branch
    says: "Child processes re-import the app".

    ``load_plugins()`` is called from ``sglang.launch_server``'s ``__main__``,
    ``entrypoints/engine.py``, the scheduler, the DP controller and the
    detokenizer. It is never called from a spawned HTTP worker, and uvicorn
    knows nothing about it. So the process that answers traffic loads no
    plugin, registers no hook, and mounts no route -- while every scheduler
    looks correctly hooked, which is what makes this failure so quiet. The
    engine boots to READY and the first reload answers 404.

    Redirecting the path to :mod:`compiler_adapter.http_app` loads the plugins
    inside each serving worker, so every worker mounts the route. An operator
    override is left alone: a path we do not control may wrap the app for
    reasons of its own, and silently replacing it would be worse than
    refusing.
    """
    current = os.environ.get(HTTP_APP_PATH_ENV)
    if current and current != _DEFAULT_HTTP_APP_PATH:
        if current == HTTP_APP_PATH:
            return current
        raise Refused(
            f"{HTTP_APP_PATH_ENV}={current} is not the engine's default, so "
            f"the hot-reload route cannot be mounted in the spawned HTTP "
            f"workers; serve {HTTP_APP_PATH} (which loads the plugins first) "
            f"or run one tokenizer worker")
    os.environ[HTTP_APP_PATH_ENV] = HTTP_APP_PATH
    return HTTP_APP_PATH


def resolve_tokenizer_worker_target() -> str | None:
    """Where the worker-init hook has to attach, or ``None``.

    The route mounts from the tokenizer worker's own ``__init__``, so the
    hook target must name the class the engine actually builds. On the
    image under test that is
    ``multi_tokenizer_mixin.TokenizerWorker.__init__``, but newer SGLang
    trees take the class from ``ServerArgs.get_tokenizer_worker_class()``
    -- a ``TokenizerManager`` subclass -- and no longer define
    ``TokenizerWorker`` at all. Hooking the old name there registers a
    hook nothing ever calls: nothing mounts, and every reload answers 404
    after a full boot. Returning the resolved target, or ``None``, lets
    the caller refuse at boot instead.

    Only already-imported modules are inspected. Importing
    ``sglang.srt.server_args`` from here would drag in the quantization
    stack, which calls ``torch.cuda.get_device_properties(0)`` at import
    time and raises without a GPU -- so a CPU-side caller asking whether
    the election is available would crash instead of being answered. By
    the time the engine installs its hooks both modules are loaded.
    """
    server_args = sys.modules.get("sglang.srt.server_args")
    ServerArgs = getattr(server_args, "ServerArgs", None)
    worker_class = getattr(ServerArgs, "get_tokenizer_worker_class", None)
    if callable(worker_class):
        try:
            resolved = worker_class()
        except BaseException:
            resolved = None
        if isinstance(resolved, type):
            return (
                f"{resolved.__module__}.{resolved.__qualname__}.__init__")
    module_name, _, attribute = _TOKENIZER_WORKER_INIT_TARGET.rpartition(
        ".__init__")[0].rpartition(".")
    module = sys.modules.get(module_name)
    if module is None:
        try:
            module = importlib.import_module(module_name)
        except BaseException:
            return None
    if getattr(module, attribute, None) is None:
        return None
    return _TOKENIZER_WORKER_INIT_TARGET


def _elect_owner(output_dir: Path, endpoint: str) -> int | None:
    """Claim the right to bind the scheduler RPC channel, or return ``None``.

    A ZMQ endpoint has exactly one binder, and with attention-DP the engine
    makes that endpoint TCP, so a second binder is refused outright. The
    election is the ``flock`` on this file: the worker that holds it binds,
    and it holds it for as long as the process lives. If that worker dies the
    kernel drops the lock, so the next worker to ask becomes the owner --
    which is what makes the election survive a worker restart.
    """
    import fcntl

    path = output_dir / "control" / "owner.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    # Leaked on purpose: closing the descriptor releases the election.
    _write_record(output_dir / "control" / "owner.json", {
        "schema_version": OWNER_SCHEMA,
        "pid": os.getpid(),
        "relay_endpoint": endpoint,
        "rpc_endpoint": None,
    })
    return descriptor


def relay_receive_timeout_s() -> float:
    """How long a relayed request waits for the owner's answer."""
    return REPLY_TIMEOUT_S + RELAY_RECEIVE_MARGIN_S


def owner_is_alive(output_dir: Path) -> bool:
    """Is some process still holding the election?

    The lock is the liveness signal: the kernel drops a ``flock`` when the
    holder dies, however it died, so a free lock means no owner. Taking it
    briefly here is safe because the owner holds it for its whole life.
    """
    import fcntl

    path = output_dir / "control" / "owner.lock"
    try:
        descriptor = os.open(path, os.O_RDWR)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    finally:
        os.close(descriptor)


def _rpc_replies(reply, expected: int) -> list:
    if expected == 1:
        return [reply]
    return reply if isinstance(reply, list) else [reply]


def _rank_processes_gone(output_dir: Path, ranks) -> list[int]:
    """The ranks whose own published process is provably gone.

    Read from the progress records the step loops already write, so this
    costs no collective: asking the ranks would be the r22 hazard, and a
    peer that died is exactly the case that cannot answer. A rank with no
    readable record, or no pid in it, is not reported: unknown is not
    death, and naming a live rank as gone would be the worse error.
    """
    gone = []
    for rank in ranks:
        path = Path(output_dir) / "progress" / f"rank-{rank}.json"
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        pid = record.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool):
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            gone.append(rank)
        except OSError:
            # Alive but not signallable from here, or unreadable: that
            # cannot establish death.
            continue
    return gone


def _no_reply_error(output_dir: Path, ranks, waited_s: float) -> str:
    """Why a control call has no reply, in the terms an operator needs.

    The wait is reported as the time actually spent rather than as
    ``REPLY_TIMEOUT_S``. On beta TP2 the peer died about 50 s into a swap
    and the answer still read "no reply within 600 s", which sent the
    reader looking for a slow engine instead of a dead one, and made the
    570 s that followed look like the declared bound working normally.
    """
    waited = f"no reply within {waited_s:.0f} s"
    gone = _rank_processes_gone(output_dir, ranks)
    if gone:
        return (
            f"{waited} (of a {REPLY_TIMEOUT_S:.0f} s bound): scheduler "
            f"ranks {gone} are gone, so no reply can arrive; cold-boot "
            "this engine")
    return f"{waited} (of a {REPLY_TIMEOUT_S:.0f} s bound)"


async def _sample_request_gauges(
        *, output_dir: Path, ranks: int,
) -> tuple[dict, list[str]]:
    """The gauges, read from the records the step loops write.

    Asked for over ``GAUGE_RPC_METHOD`` this was the r22 hazard in its
    purest form: a collective issued during drain, i.e. deliberately while
    requests are still running, so a peer being mid-forward is not a race
    but the expected state. The step loop already publishes the gauges in
    its progress record, so draining is now a file read.
    """
    problems: list[str] = []
    records = {}
    for rank in range(ranks):
        path = output_dir / "progress" / f"rank-{rank}.json"
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            problems.append(
                f"gauge rank {rank} left no readable record: {error}")
            continue
        if (
            record.get("rank") != rank
            or not isinstance(record.get("drained"), bool)
        ):
            detail = record.get("gauges_error")
            problems.append(
                f"gauge rank {rank} left no usable gauges"
                + (f": {detail}" if detail else ""))
            continue
        records[rank] = record
    if len(records) != ranks:
        problems.append(
            f"expected {ranks} gauge records, found {len(records)}")
    return {
        "records": [records[rank] for rank in sorted(records)],
    }, problems


async def _gate_on_forward_progress(
        worker: _RpcWorker, outstanding: list[str], *, output_dir: Path,
        ranks: int, control_fanout: int, baseline: dict,
        acknowledged_after_ns: int | None = None,
        timeout_seconds: float = PROGRESS_GATE_TIMEOUT_S,
) -> dict:
    """Prove every rank still steps after a collective control RPC.

    A reply proves a rank ran the RPC method body. It does not prove the
    rank left ``handle_rpc_request``, whose ``barrier`` sits *outside* that
    method's ``try`` -- so a rank whose peers never received the request
    replies and then blocks forever. r21 spent a whole boot discovering
    that at the traffic client's 900 s timeout.

    The records are read from the files the ranks write from their own
    step loops, never asked for over an RPC. Control runs before traffic,
    so no work is in flight: a healthy rank proves itself by publishing a
    fresh idle record after the reply. A busy rank must still advance its
    forward counter. A rank stuck in the barrier does neither, so its file
    stops changing and the gate refuses it. The acknowledgment and rank
    timestamps must share the host's ``CLOCK_MONOTONIC`` domain.
    """
    import asyncio

    deadline = time.monotonic() + timeout_seconds
    started = time.monotonic()
    problems: list[str] = []
    while True:
        current = read_forward_progress(output_dir, range(ranks))
        stalled = []
        evidence = {}
        for rank in range(ranks):
            value = current.get(rank)
            before = baseline.get(rank)
            if value is None:
                stalled.append(rank)
                continue
            forward_ct = value[1]
            wrote_ns = value[2]
            idle = value[3]
            advanced = (
                isinstance(forward_ct, int)
                and not isinstance(forward_ct, bool)
                and (
                    before is None
                    or forward_ct != before[1]
                )
            )
            fresh_idle = (
                acknowledged_after_ns is not None
                and idle is True
                and isinstance(wrote_ns, int)
                and not isinstance(wrote_ns, bool)
                and wrote_ns > acknowledged_after_ns
            )
            if not advanced and not fresh_idle:
                stalled.append(rank)
                continue
            evidence[str(rank)] = (
                "forward_progress" if advanced else "fresh_idle")
        if not stalled:
            return {
                "seconds": time.monotonic() - started,
                "ranks": sorted(current),
                "evidence": evidence,
            }
        problems = [f"rank {rank} did not step" for rank in stalled]
        if time.monotonic() >= deadline:
            raise ControlDeliveryError(
                "the engine did not resume forward progress on every rank "
                f"within {timeout_seconds:.0f} s of a collective control "
                f"RPC ({'; '.join(problems) or 'no reply'}); a rank that "
                "missed the request is inside handle_rpc_request's barrier "
                "and will not leave it, so the engine is untrusted and "
                "must be cold booted")
        await asyncio.sleep(0.5)


async def _wait_for_scheduler_drain(
        *, output_dir: Path, ranks: int, timeout_seconds: float,
) -> dict:
    import asyncio

    deadline = time.monotonic() + timeout_seconds
    while True:
        last, problems = await _sample_request_gauges(
            output_dir=output_dir,
            ranks=ranks,
        )
        undrained = [
            record for record in last["records"]
            if record.get("drained") is not True
        ]
        if not problems and not undrained:
            return last
        if time.monotonic() >= deadline:
            detail = problems or [
                f"rank {record['rank']} gauges are not drained"
                for record in undrained
            ]
            raise TimeoutError(
                "scheduler request drain did not reach zero: "
                + "; ".join(detail))
        await asyncio.sleep(0.25)


async def _acquire_file_lock(path: Path, timeout_seconds: float):
    import asyncio
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            try:
                fcntl.flock(
                    descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return descriptor
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "another hot-reload attempt holds the engine lock")
                await asyncio.sleep(0.1)
    except BaseException:
        os.close(descriptor)
        raise


def _release_file_lock(descriptor: int) -> None:
    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _relay_endpoint(output_dir: Path) -> str:
    """Where non-owner workers hand their request body to the owner."""
    path = output_dir / "control" / "relay.sock"
    # A unix socket path is capped near 104 bytes, so a deep evidence
    # directory would make the bind fail. Fall back to a short name both
    # the owner and the relays derive the same way.
    if len(str(path)) > 100:
        path = (Path(tempfile.gettempdir())
                / f"npc-relay-{_instance_scope(output_dir)}.sock")
    return f"ipc://{path}"


def _instance_scope(output_dir: Path) -> str:
    """A name unique to one engine instance.

    The evidence directory is per engine, so two engines on one machine get two
    scopes and never elect a shared owner, even when the fallback puts the
    relay socket in a directory they both can write.
    """
    return hashlib.sha256(
        str(output_dir.resolve()).encode()).hexdigest()[:16]


def _mount_relay_route(app, output_dir: Path, endpoint: str) -> None:
    """Mount ``ROUTE`` on a worker that lost the election.

    This worker never binds the scheduler channel. It forwards the request
    body to the owner and returns the owner's own answer, so a reload is
    identical whichever worker FastAPI picked. If the owner is gone the relay
    says so by name instead of hanging: ``REQ`` would queue the message
    forever against a dead peer, so the send and the receive are both
    bounded, and a half-open socket is discarded rather than retried.
    """
    Body, ORJSONResponse = compat.fastapi()
    AuthLevel, auth_level = compat.auth()

    async def forward(body: dict) -> tuple[dict, int]:
        return await asyncio.get_running_loop().run_in_executor(
            None, relay_to_owner, endpoint, body, output_dir)

    @app.post(ROUTE)
    @auth_level(AuthLevel.ADMIN_FORCE)
    async def nexusprof_hot_reload_relay(body: dict = Body(...)):
        answer, status = await forward(body)
        return ORJSONResponse(answer, status_code=status)


def relay_to_owner(
        endpoint: str, body: dict, output_dir: Path,
) -> tuple[dict, int]:
    """Hand one control request to the owner and return its own answer.

    Liveness comes from the election lock, never from a timeout. A silent
    owner that still holds the lock is working -- a swap can legitimately
    take minutes -- so the relay keeps waiting as long as the lock is held,
    up to the owner's own ``REPLY_TIMEOUT_S`` plus a margin. Giving up first
    would report a slow-but-successful swap as a failure and make the broker
    blame a good digest and cold-reboot a healthy engine.

    Two details make that safe rather than a hang. ``zmq.IMMEDIATE`` keeps a
    ``REQ`` from quietly queueing the request against an endpoint nobody is
    bound to -- without it the send returns at once and only the receive
    waits, so an absent owner would cost the full receive bound before
    anyone checked the lock. And the receive is polled in short slices, with
    the lock re-checked on each one, so an owner that dies mid-request is
    noticed in about a slice instead of at the deadline. The socket is
    discarded either way, so a half-open connection is never reused.
    """
    zmq = compat.zmq()

    if not owner_is_alive(output_dir):
        return _no_owner(endpoint), 503
    context = zmq.Context(1)
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.IMMEDIATE, 1)
    socket.setsockopt(zmq.SNDTIMEO, int(RELAY_SEND_TIMEOUT_S * 1000))
    socket.setsockopt(zmq.RCVTIMEO, int(RELAY_POLL_SLICE_S * 1000))
    try:
        socket.connect(endpoint)
        socket.send_json(body)
        answer = _await_owner(socket, endpoint, output_dir)
    except zmq.Again:
        return _no_owner(endpoint), 503
    except _OwnerExited as error:
        return {
            "error": f"engine_control_owner_exited: {error}",
            "relayed_by": os.getpid(),
        }, 503
    except _OwnerSilent as error:
        return {
            "error": f"engine_control_owner_silent: {error}",
            "relayed_by": os.getpid(),
        }, 504
    except zmq.ZMQError as error:
        return {
            "error": f"engine_control_owner_unreachable: {endpoint}: {error}",
            "relayed_by": os.getpid(),
        }, 503
    finally:
        socket.close(linger=0)
        context.term()
    status = int(answer.pop("_status", 500))
    answer["relayed_by"] = os.getpid()
    return answer, status


class _OwnerSilent(RuntimeError):
    """The owner held the election for the whole deadline without answering."""


class _OwnerExited(RuntimeError):
    """The owner held the election when the request was sent, then let go.

    Not the same event as "no owner": the request reached a live owner and
    the relay waited on it, so saying nobody held the election hides how
    long the owner was busy before it went (ona v6 boot 1, 2026-11-11).
    """


def _no_owner(endpoint: str) -> dict:
    return {
        "error": "engine_control_owner_unreachable: nobody holds the "
                 f"engine-control election for {endpoint}",
        "relayed_by": os.getpid(),
    }


def _await_owner(socket, endpoint: str, output_dir: Path) -> dict:
    """Wait for the owner's answer, re-checking the election as we go."""
    zmq = compat.zmq()

    deadline = time.monotonic() + relay_receive_timeout_s()
    started = time.monotonic()
    while True:
        try:
            return socket.recv_json()
        except zmq.Again:
            pass
        if not owner_is_alive(output_dir):
            raise _OwnerExited(
                f"the owner held the election for {endpoint} when the "
                f"request was sent and exited after "
                f"{time.monotonic() - started:.0f} s without answering")
        if time.monotonic() >= deadline:
            raise _OwnerSilent(
                "the owner still holds the election but did not answer "
                f"within {relay_receive_timeout_s():.0f} s")


def _serve_relayed_requests(serve, output_dir: Path, endpoint: str, loop):
    """Answer other workers' relayed control requests, in the owner.

    The relay terminates here: a relayed body runs through the same ``serve``
    that the owner's own route runs, under the same lock, so a rank is never
    asked twice for one request.

    The socket is a ``REP`` on its own thread, but the coroutine is submitted
    to the owner's *own* event loop. ``serve`` closes over an
    ``asyncio.Lock`` and the ``outstanding`` list, and an asyncio lock is
    bound to the loop that created it: running a relayed body on a second
    loop would either deadlock against the owner's own route or raise
    ``RuntimeError`` for a future attached to a different loop. One loop
    keeps the mutual exclusion real.
    """
    zmq = compat.zmq()

    context = zmq.Context(1)
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.SNDTIMEO, int(RELAY_SEND_TIMEOUT_S * 1000))
    Path(endpoint.removeprefix("ipc://")).parent.mkdir(
        parents=True, exist_ok=True)
    # Bind on the calling thread: a listener that cannot bind must fail the
    # mount, not die quietly inside a daemon thread and leave every relayed
    # request answering "owner unreachable".
    socket.bind(endpoint)

    # A ZMQ socket belongs to one thread, so the listener owns it for its
    # whole life and a caller stops it with this event rather than by
    # closing the socket underneath it.
    stop = threading.Event()
    socket.setsockopt(zmq.RCVTIMEO, 200)

    def run() -> None:
        try:
            while not stop.is_set():
                try:
                    body = socket.recv_json()
                except zmq.Again:
                    continue
                except zmq.ZMQError:
                    return
                try:
                    answer, status = asyncio.run_coroutine_threadsafe(
                        serve(body), loop,
                    ).result()
                except BaseException as error:  # pragma: no cover
                    answer, status = {"error": repr(error)}, 500
                answer["_status"] = status
                try:
                    socket.send_json(answer)
                except zmq.ZMQError:
                    # The relaying worker gave up; take the next one.
                    pass
        finally:
            socket.close(linger=0)
            context.term()

    thread = threading.Thread(
        target=run, name="nexusprof-engine-control-relay", daemon=True)
    thread.start()

    def shutdown() -> None:
        stop.set()
        thread.join(5.0)

    return shutdown
