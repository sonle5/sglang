"""The hot-reload HTTP route."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
import uuid
from pathlib import Path

from . import compat
from .channel import collect_ranks, read_forward_progress
from .constants import (
    PROGRESS_GATE_TIMEOUT_S,
    REPLAYS_TEXT,
    REPLY_TIMEOUT_S,
    ROUTE,
    RPC_METHOD,
    SWAP_AGREEMENT,
    SWAP_PAUSE_MODE,
    SWAP_REPLACES,
    UNTRUSTED_STATUS,
)
from .errors import ControlDeliveryError, ControlRefusal
from .progress import (
    await_prepared,
    clear_prepare_request,
    paused_ranks,
    sample_forward_progress,
    verify_quiesced,
)
from .records import _write_record
from .relay import (
    _acquire_file_lock,
    _file_lock_held,
    _gate_on_forward_progress,
    _no_reply_error,
    _release_file_lock,
)
from .request import parse_request, parse_stock_forward
from .text_replay import declared_replay_key
from .watchdog import _ForwardWatchdog, _watchdog_seconds


def _process_state_left(records: list[dict]) -> dict:
    """By rank, the torch state an undone load could not put back."""
    return {
        str(record.get("rank")): record["process_state_left"]
        for record in records
        if record.get("process_state_left")
    }


def _teardown_left(records: list[dict]) -> dict:
    """By rank, why a candidate's ``teardown()`` left neither forward
    serving as it was (nexus-compiler#722)."""
    return {
        str(record.get("rank")): record["teardown_left"]
        for record in records
        if record.get("teardown_left")
    }


def _undo_failed(records: list[dict]) -> dict:
    """By rank, why a load over an installed candidate failed its undo
    stage (nexus-compiler#722). A replacement writes its ``undo_group``
    only once every rank passed the undo, so one without it did not
    pass, nor did one whose status says so."""
    failed = {}
    for record in records:
        if "replaced" not in record:
            continue
        if record.get("status") == "undo failed" or "undo_group" not in record:
            failed[str(record.get("rank"))] = record.get("undo_error") or (
                "undo failed" if record.get("status") == "undo failed" else ""
            )
    return failed


def _held_path(output_dir: Path) -> Path:
    """Written when an attempt leaves SGLang's pause on; removed on continue."""
    return output_dir / "control" / "held-paused.json"


def _mount_route(app, output_dir: Path, ranks: int, *, leaders: int = 1) -> None:
    """Serve ``ROUTE`` through SGLang's own control plane.

    The pause, the swap and the continue are ordinary SGLang control
    requests sent from this worker's ``TokenizerManager``: SGLang routes
    them through its multi-tokenizer router when there is one, broadcasts
    them to every DP leader (including under
    ``--enable-dp-attention-local-control-broadcast``), and merges the
    replies. The adapter builds no channel and addresses no rank, so every
    tokenizer worker mounts this same route, and the file lock below
    serializes them.
    """
    if getattr(app, "_compiler_engine_control_mounted", None) == ROUTE:
        return
    Body, ORJSONResponse = compat.fastapi()

    timeout_seconds = _watchdog_seconds()
    lock_path = output_dir / "control" / "hot-reload.lock"
    runtime = {"pid": None, "watchdog": None, "lock": None}

    def sample_progress():
        """Read what the ranks wrote, without asking them anything.

        A file read cannot block, so the watchdog's bound is the one it
        declares; a control RPC here would also be a collective issued
        while ranks may be mid-forward, which is what wedged r22.
        """
        return sample_forward_progress(output_dir, range(ranks))

    def ensure_runtime():
        """Create all loop/thread state after the server has forked a worker."""
        pid = os.getpid()
        if runtime["pid"] == pid:
            return runtime
        watchdog = _ForwardWatchdog(
            sample=sample_progress,
            record=lambda record: _write_record(
                output_dir / "watchdog" / f"worker-{pid}.json", record
            ),
            stop_engine=lambda: os.kill(os.getpid(), signal.SIGQUIT),
            timeout_seconds=timeout_seconds,
            poll_seconds=max(0.1, min(1.0, timeout_seconds / 10)),
            expected_ranks=range(ranks),
            # The route holds this lock for its whole attempt, and pauses
            # only its own worker's watchdog: every other worker skips while
            # the lock is held, so a reload is never read as a hang.
            busy=lambda: _file_lock_held(lock_path),
        )
        runtime.update({"pid": pid, "watchdog": watchdog, "lock": asyncio.Lock()})
        watchdog.start()
        return runtime

    async def serve(body: dict) -> tuple[dict, int]:
        """Pause, swap on every rank once, and continue."""
        state = ensure_runtime()
        try:
            (
                job,
                forward,
                forward_sha256,
                restore,
                recapture_roles,
            ) = parse_request(body)
            stock_forward = parse_stock_forward(body)
        except ValueError as error:
            return {"error": str(error)}, 400
        watchdog = state["watchdog"]
        watchdog.pause()
        paused = False
        pause_sent = False
        held_before = []
        safe_to_resume = True
        file_lock = None
        response = {
            "success": False,
            "served_by": os.getpid(),
            "swap_agreement": SWAP_AGREEMENT,
            "swap_replaces": SWAP_REPLACES,
        }
        replay_key = declared_replay_key(output_dir, ranks)
        if replay_key is not None:
            response[REPLAYS_TEXT] = replay_key
        status_code = 500
        tokenizer_manager = compat.global_state()().tokenizer_manager
        try:
            async with state["lock"]:
                file_lock = await _acquire_file_lock(lock_path, REPLY_TIMEOUT_S)
                attempt = uuid.uuid4().hex
                response.update(
                    attempt=attempt,
                    expected_ranks=list(range(ranks)),
                    rank_count=ranks,
                    leader_count=leaders,
                )
                _write_record(
                    output_dir / "control" / "active-attempt.json",
                    {"job": job, "attempt": attempt},
                )
                # An engine an earlier attempt left paused (a mixed forward,
                # or torch state an undo left) may be continued only by a
                # swap that succeeds: a refusal below leaves the state that
                # paused it, not a baseline. Both must hold: this route's
                # own note that it left the pause on, and SGLang's flag in
                # the progress records. The flag alone lags a continue until
                # each loop passes again, and the note alone outlives a
                # cold boot.
                if _held_path(output_dir).exists():
                    held_before = paused_ranks(output_dir, range(ranks))
                # Under tokenizer_worker_num > 1, SGLang answers a pause
                # and a continue only from this worker's handle_loop, which
                # it starts on the worker's first request, not on these
                # two. A worker that has served no request would wait out
                # the deadline; SGLang's other control calls start it so.
                tokenizer_manager.auto_create_handle_loop()
                pause_sent = True
                # SGLang's own pause, in place: every scheduler stops at
                # its next batch boundary and holds its requests, which
                # resume on the new forward once generation continues.
                paused = True
                try:
                    await asyncio.wait_for(
                        tokenizer_manager.pause_generation(
                            compat.pause_request()(mode=SWAP_PAUSE_MODE)
                        ),
                        REPLY_TIMEOUT_S,
                    )
                except BaseException as error:
                    # Nothing was swapped, but SGLang's control plane did
                    # not answer its own pause: the engine, not the
                    # candidate, is in question. Continue (the finally
                    # below) and answer untrusted, never a refusal.
                    response.update(
                        untrusted=True,
                        error=f"pause_generation got no answer: {error!r}",
                    )
                    status_code = UNTRUSTED_STATUS
                    return response, status_code
                response["pause"] = {"mode": SWAP_PAUSE_MODE}
                # Paused is SGLang's word; this checks it from the files
                # the ranks write, at no collective's cost. A rank still
                # moving its counter would enter its next DP collective
                # beside the swap, which is what wedged r22. Both polls
                # sleep, so they run off the event loop that also serves
                # this worker's generation traffic.
                try:
                    response["quiesced"] = await asyncio.to_thread(
                        verify_quiesced, output_dir, range(ranks)
                    )
                except ControlRefusal:
                    # No rank has received anything, so a client may ask
                    # again (nexus-compiler#722 retries a restore).
                    response["refused_at"] = "quiesce"
                    raise
                # Phase one of the swap. The commit below is a real
                # collective -- it rebuilds graphs on every rank -- so no
                # rank may receive it until every rank has said it is
                # ready for one. A missing ack refuses before anything is
                # sent, leaving every rank outside the collective.
                response["prepared"] = await asyncio.to_thread(
                    await_prepared, output_dir, range(ranks), attempt
                )
                # Taken before the send, because the gate below asks
                # whether each rank moved *past* where it was when the
                # collective request went out.
                progress_baseline = read_forward_progress(output_dir, range(ranks))
                parameters = {"restore": restore, "job": job, "attempt": attempt}
                if forward is not None:
                    parameters["forward"] = forward
                    parameters["forward_sha256"] = forward_sha256
                if stock_forward:
                    parameters["stock_forward"] = True
                if recapture_roles is not None:
                    parameters["recapture_roles"] = json.dumps(recapture_roles)
                swap_sent_ns = time.monotonic_ns()
                try:
                    # collective_rpc has no deadline of its own.
                    reply = await asyncio.wait_for(
                        tokenizer_manager.collective_rpc(
                            compat.rpc_input()(method=RPC_METHOD, parameters=parameters)
                        ),
                        REPLY_TIMEOUT_S,
                    )
                except BaseException as error:
                    # The request may have reached some ranks: nobody can
                    # name the baseline, so generation stays stopped.
                    safe_to_resume = False
                    reply = None
                    waited_s = (time.monotonic_ns() - swap_sent_ns) / 1e9
                    response.update(
                        safe_to_resume=False,
                        untrusted=True,
                        error=repr(error),
                        missing_reply=_no_reply_error(
                            output_dir, range(ranks), waited_s
                        ),
                        waited_seconds=round(waited_s, 3),
                    )
                    status_code = UNTRUSTED_STATUS
                progress_acknowledged_ns = time.monotonic_ns()
                records, missing = collect_ranks(output_dir / job / attempt, ranks)
                response.update(ranks=records, missing_ranks=missing)
                # Named with or without a reply (#49 review F2).
                torn = _teardown_left(records)
                if torn:
                    response["teardown_left"] = torn
                refused = {
                    str(rank): str(reason)
                    for record in records
                    for rank, reason in (record.get("ranks_failed") or {}).items()
                }
                if refused:
                    response["error"] = "rank group failed: " + "; ".join(
                        f"rank {rank}: {reason}"
                        for rank, reason in sorted(refused.items())
                    )
                    # A prepare or swap failure is undone on every rank
                    # before hot_reload raises, so with a reply the previous
                    # forward serves and generation resumes -- unless the
                    # undo left torch state behind (below). A recapture
                    # failure stops the engine itself. Without a reply,
                    # safe_to_resume is already False.
                    response["safe_to_resume"] = safe_to_resume
                undo_failed = _undo_failed(records)
                if undo_failed:
                    # The undo stage did not agree: the next file never ran,
                    # and the previous candidate is not proven back.
                    response["refused_at"] = "undo"
                    response["untrusted"] = True
                    response["safe_to_resume"] = False
                    safe_to_resume = False
                    status_code = UNTRUSTED_STATUS
                if reply is not None:
                    # SGLang merged every rank's answer: success only if
                    # none failed, and the distinct failures joined.
                    response.update(success=reply.success, message=reply.message)
                    ok = (
                        reply.success is True
                        and not missing
                        and len(records) == ranks
                        and all(
                            record.get("status") == "reloaded"
                            and record.get("adopted") == record.get("modules")
                            for record in records
                        )
                    )
                    status_code = 200 if ok else 409
                    if undo_failed:
                        status_code = UNTRUSTED_STATUS
                    left = _process_state_left(records)
                    # A rank already on its baseline swapped nothing.
                    committed = [
                        record
                        for record in records
                        if record.get("status") == "reloaded"
                        and not record.get("baseline")
                    ]
                    mixed = not ok and bool(committed)
                    if mixed:
                        # Some ranks committed and the swap still failed:
                        # under pp>1 each stage runs its own transaction in
                        # turn, so an earlier stage can commit before a
                        # later one refuses. No one forward serves.
                        response["mixed_forward"] = sorted(
                            str(record.get("rank")) for record in committed
                        )
                    if left or mixed or torn or undo_failed:
                        # The undo could not return torch's flags or the
                        # parameters the candidate's file moved, did not
                        # agree over the ranks, some ranks kept the
                        # candidate, or its teardown() raised or ran in a
                        # failed restore: the previous forward is not what
                        # serves.
                        if left:
                            response["process_state_left"] = left
                        response["untrusted"] = True
                        response["safe_to_resume"] = False
                        safe_to_resume = False
                        status_code = UNTRUSTED_STATUS
                    if ok and not undo_failed:
                        # A reply proves the rank left the RPC method, not
                        # that every rank is stepping again. Resume, then
                        # require each rank to step before this engine is
                        # handed back as healthy.
                        paused = False
                        if not await _resume(tokenizer_manager, response):
                            safe_to_resume = False
                            status_code = UNTRUSTED_STATUS
                        else:
                            response["progress_gate"] = await _gate_on_forward_progress(
                                output_dir=output_dir,
                                ranks=ranks,
                                baseline=progress_baseline,
                                acknowledged_after_ns=progress_acknowledged_ns,
                                timeout_seconds=PROGRESS_GATE_TIMEOUT_S,
                            )
                if undo_failed and not response.get("error"):
                    reasons = {
                        rank: reason for rank, reason in undo_failed.items() if reason
                    }
                    if reasons:
                        response["error"] = "undo failed: " + "; ".join(
                            f"rank {rank}: {reason}"
                            for rank, reason in sorted(reasons.items())
                        )
                    else:
                        response["error"] = (
                            reply.message
                            if reply is not None and reply.message
                            else "undo failed"
                        )
        except ControlRefusal as error:
            # A clean refusal happens before any scheduler receives the
            # swap, so this is the candidate's 409 and generation resumes
            # in the ``finally`` below.
            response["error"] = str(error)
            response["safe_to_resume"] = True
            status_code = 409
        except ControlDeliveryError as error:
            # The swap was attempted and the engine did not prove it is
            # stepping again: answer a status the client cannot void and
            # leave generation stopped.
            response["success"] = False
            response["error"] = str(error)
            response["untrusted"] = True
            response["safe_to_resume"] = False
            safe_to_resume = False
            status_code = UNTRUSTED_STATUS
        except TimeoutError as error:
            response["error"] = str(error)
            status_code = 409
        except BaseException as error:
            response["error"] = repr(error)
            status_code = 500
        finally:
            if file_lock is not None:
                _release_file_lock(file_lock)
            # The prepare request is consumed, whichever way this ended.
            # Left behind, a later swap could read a stale ack as
            # permission to commit; the acks also expire on their own.
            clear_prepare_request(output_dir)
            watchdog.resume()
            if paused and safe_to_resume and held_before:
                # Nothing this attempt did returned the engine to one
                # forward, so it stays as the earlier answer left it.
                response.update(
                    safe_to_resume=False,
                    untrusted=True,
                    held_paused=held_before,
                )
                status_code = UNTRUSTED_STATUS
            elif paused and safe_to_resume:
                if not await _resume(tokenizer_manager, response):
                    status_code = UNTRUSTED_STATUS
            if response.get("resumed") is True:
                _held_path(output_dir).unlink(missing_ok=True)
            elif pause_sent:
                _write_record(
                    _held_path(output_dir), {"attempt": response.get("attempt")}
                )
        return response, status_code

    compat.require_admin(ROUTE)

    @app.post(ROUTE)
    async def compiler_hot_reload(body: dict = Body(...)):
        answer, status = await serve(body)
        return ORJSONResponse(answer, status_code=status)

    app._compiler_engine_control_mounted = ROUTE


async def _resume(tokenizer_manager, response: dict) -> bool:
    """SGLang's own continue, which reaches every worker and scheduler.

    Bounded like the other control calls: SGLang's has no deadline. A
    failure is recorded as untrusted -- generation may be stopped on some
    ranks, and nothing this route can say makes the engine usable -- and
    ``False`` is returned so the caller answers the untrusted status.
    """
    try:
        await asyncio.wait_for(
            tokenizer_manager.continue_generation(
                compat.continue_request()(torch_empty_cache=False)
            ),
            REPLY_TIMEOUT_S,
        )
    except BaseException as error:
        response.update(
            success=False,
            resumed=False,
            resume_error=repr(error),
            safe_to_resume=False,
            untrusted=True,
        )
        return False
    response["resumed"] = True
    return True
