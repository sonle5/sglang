"""Several tokenizer workers: loading the plugin in each, and the shared
file evidence the route reads.

Every worker mounts the real route. SGLang's own control plane carries the
pause, the swap and the continue from whichever worker FastAPI picked, so
no worker is elected and none relays to another.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import time
from pathlib import Path

from .channel import read_forward_progress
from .constants import (
    _DEFAULT_HTTP_APP_PATH,
    _TOKENIZER_WORKER_INIT_TARGET,
    HTTP_APP_PATH,
    HTTP_APP_PATH_ENV,
    PROGRESS_GATE_TIMEOUT_S,
    REPLY_TIMEOUT_S,
)
from .errors import ControlDeliveryError, Refused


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
            f"or run one tokenizer worker"
        )
    os.environ[HTTP_APP_PATH_ENV] = HTTP_APP_PATH
    return HTTP_APP_PATH


def resolve_tokenizer_worker_target() -> str | None:
    """Where the worker-init hook has to attach, or ``None``.

    The route mounts from the tokenizer worker's own ``__init__``, so the
    hook target must name the class the engine actually builds. This tree
    takes the class from ``ServerArgs.get_tokenizer_worker_class``, an
    instance method that ignores ``self`` and returns ``TokenizerManager``
    (``TokenizerWorker`` was folded into it). Hooking a name the engine
    does not build registers a hook nothing ever calls: nothing mounts,
    and every reload answers 404 after a full boot. Returning the resolved
    target, or ``None``, lets the caller refuse at boot instead.

    Only already-imported modules are inspected. Importing
    ``sglang.srt.server_args`` from here would drag in the quantization
    stack, which calls ``torch.cuda.get_device_properties(0)`` at import
    time and raises without a GPU -- so a CPU-side caller asking whether
    the route can be mounted would crash instead of being answered. By
    the time the engine installs its hooks both modules are loaded.
    """
    server_args = sys.modules.get("sglang.srt.server_args")
    ServerArgs = getattr(server_args, "ServerArgs", None)
    worker_class = getattr(ServerArgs, "get_tokenizer_worker_class", None)
    if callable(worker_class):
        try:
            resolved = worker_class(None)
        except BaseException:
            resolved = None
        if isinstance(resolved, type):
            return f"{resolved.__module__}.{resolved.__qualname__}.__init__"
    module_name, _, attribute = _TOKENIZER_WORKER_INIT_TARGET.rpartition(".__init__")[
        0
    ].rpartition(".")
    module = sys.modules.get(module_name)
    if module is None:
        try:
            module = importlib.import_module(module_name)
        except BaseException:
            return None
    if getattr(module, attribute, None) is None:
        return None
    return _TOKENIZER_WORKER_INIT_TARGET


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
            "this engine"
        )
    return f"{waited} (of a {REPLY_TIMEOUT_S:.0f} s bound)"


async def _gate_on_forward_progress(
    *,
    output_dir: Path,
    ranks: int,
    baseline: dict,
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
            paused = value[4]
            advanced = (
                isinstance(forward_ct, int)
                and not isinstance(forward_ct, bool)
                and (before is None or forward_ct != before[1])
            )
            fresh_idle = (
                acknowledged_after_ns is not None
                and idle is True
                # A paused loop keeps writing fresh idle records, so only
                # one that left SGLang's pause is evidence of a resume.
                and paused is False
                and isinstance(wrote_ns, int)
                and not isinstance(wrote_ns, bool)
                and wrote_ns > acknowledged_after_ns
            )
            if not advanced and not fresh_idle:
                stalled.append(rank)
                continue
            evidence[str(rank)] = "forward_progress" if advanced else "fresh_idle"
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
                "must be cold booted"
            )
        await asyncio.sleep(0.5)


async def _acquire_file_lock(path: Path, timeout_seconds: float):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return descriptor
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "another hot-reload attempt holds the engine lock"
                    )
                await asyncio.sleep(0.1)
    except BaseException:
        os.close(descriptor)
        raise


def _file_lock_held(path: Path) -> bool:
    """Whether some attempt, in any worker, holds the lock at ``path``."""
    import fcntl

    try:
        descriptor = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    finally:
        os.close(descriptor)


def _release_file_lock(descriptor: int) -> None:
    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)
