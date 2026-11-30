"""The hot-reload HTTP route."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import signal
import threading
import time
import uuid

from . import compat
from .channel import (
    _AddressedSchedulerChannel,
    _RpcWorker,
    _await_rpc,
    _bind_addressed_scheduler_socket,
    _control_channel_wiring,
    _decode_rpc,
    _encode_rpc,
    collect_ranks,
    read_forward_progress,
)
from .constants import (
    COLLECTIVE_SWAP_PAUSE_MODE,
    DRAIN_TIMEOUT_S,
    PROGRESS_GATE_TIMEOUT_S,
    REPLY_TIMEOUT_S,
    ROUTE,
    RPC_METHOD,
    SCHEDULER_CONTINUE_RPC_METHOD,
    SCHEDULER_PAUSE_MODE,
    SCHEDULER_PAUSE_RPC_METHOD,
    UNTRUSTED_STATUS,
)
from .errors import ControlDeliveryError, ControlRefusal, ControlUndelivered
from .progress import (
    await_prepared,
    clear_prepare_request,
    sample_forward_progress,
    verify_quiesced,
)
from .records import _write_record
from .relay import (
    _acquire_file_lock,
    _elect_owner,
    _gate_on_forward_progress,
    _mount_relay_route,
    _no_reply_error,
    _rank_processes_gone,
    _relay_endpoint,
    _release_file_lock,
    _rpc_replies,
    _serve_relayed_requests,
    _wait_for_scheduler_drain,
)
from .request import parse_request, parse_stock_forward
from .topology import _require_collective_swap_pause_mode
from .watchdog import _ForwardWatchdog, _watchdog_seconds


def _process_state_left(records: list[dict]) -> dict:
    """By rank, the torch state an undone load could not put back."""
    return {
        str(record.get("rank")): record["process_state_left"]
        for record in records
        if record.get("process_state_left")
    }


def _mount_route(
        app, port_args, output_dir: Path, ranks: int, *,
        leaders: int = 1, tokenizers: int = 1, control_fanout: int = 1,
) -> None:
    """Serve ``ROUTE`` from the HTTP process over the engine's RPC socket.

    ``launch_server`` builds no RPC client of its own (only ``Engine``
    does), so the route binds the dealer the schedulers connect to. A
    reply that misses its deadline may still arrive and would answer the
    next request, so the route then refuses until the server restarts.

    With more than one tokenizer worker every spawned worker mounts this
    route, but only one of them may bind the scheduler channel. The elected
    owner binds it and runs the watchdog; the others relay the request body
    to the owner over ``relay.sock`` and the relay terminates there, so the
    schedulers still see exactly one request per rank no matter which worker
    FastAPI handed the request to.
    """
    if getattr(app, "_nexusprof_engine_control_mounted", None) == ROUTE:
        return
    Body, ORJSONResponse = compat.fastapi()
    zmq = compat.zmq()

    # sock_send/sock_recv write a single frame, but an addressed ROUTER has
    # to prepend the peer identity, so the channel encodes the payload itself.
    RpcReqInput = compat.rpc_input()

    relay_endpoint = _relay_endpoint(output_dir)
    owner_lock = _elect_owner(output_dir, relay_endpoint)
    if owner_lock is None:
        _mount_relay_route(app, output_dir, relay_endpoint)
        return
    expected_ranks, control_ranks = _control_channel_wiring(
        ranks, control_fanout)

    def connect():
        context = zmq.Context(1)
        socket = _bind_addressed_scheduler_socket(
            context, port_args.rpc_ipc_name)
        channel = _AddressedSchedulerChannel(
            socket,
            # The ranks that own an RPC socket. SGLang gives one to every
            # scheduler whose attn_tp_rank is 0, which under attention-DP is
            # one per DP leader, so the count is control_fanout and each
            # scope starts at its addressed root.
            expected_ranks=expected_ranks,
            control_ranks=control_ranks,
            encode=_encode_rpc,
            decode=_decode_rpc,
            make_request=lambda method, parameters: RpcReqInput(
                method=method, parameters=parameters),
            # A reply cannot come from a rank that has exited, so an
            # outstanding call ends on that evidence instead of waiting
            # out the whole bound. Read from the records the ranks
            # already write, because asking them is a collective and a
            # dead peer is exactly what cannot answer one.
            #
            # Every rank is probed, not only the addressed roots. A root
            # answers for its whole collective scope, so under TP2 with
            # one root the death of rank 1 -- the beta TP2 case -- is
            # what makes rank 0's reply never come. Probing roots alone
            # would miss exactly the engine this is for.
            ranks_gone=lambda: _rank_processes_gone(
                output_dir, range(ranks)),
        )
        return context, channel

    def call(connection, request: dict):
        _, channel = connection
        return channel.call(request)

    timeout_seconds = _watchdog_seconds()
    runtime = {
        "pid": None,
        "worker": None,
        "outstanding": None,
        "watchdog": None,
        "lock": None,
    }

    def sample_progress():
        """Read what the ranks wrote, without asking them anything.

        This used to issue a collective progress RPC. That is what wedged
        r22: every control RPC ends in ``handle_rpc_request``'s
        ``barrier(tp_group.cpu_group)``, which under attention-DP spans
        both DP leaders, so a probe delivered to one leader left it waiting
        on a peer that was never asked -- while that peer sat in
        ``dp_attn.all_gather`` for a batch-64 warmup on the same group.
        The safety device wedged the engine it was watching.

        It also fixes the declared-vs-effective deadline. The old path
        waited ``REPLY_TIMEOUT_S`` (600 s) for a reply before the
        watchdog's own deadline was consulted, so a watchdog that declared
        300 s fired at 600 s. A file read cannot block, so the bound is now
        the one in the record.
        """
        return sample_forward_progress(output_dir, range(ranks))

    def ensure_runtime():
        """Create all loop/thread state after Granian has forked a worker."""
        pid = os.getpid()
        if runtime["pid"] == pid:
            return runtime
        worker = _RpcWorker(connect, call)
        watchdog = _ForwardWatchdog(
            sample=sample_progress,
            record=lambda record: _write_record(
                output_dir / "watchdog" / f"worker-{pid}.json", record
            ),
            stop_engine=lambda: os.kill(os.getpid(), signal.SIGQUIT),
            timeout_seconds=timeout_seconds,
            poll_seconds=max(0.1, min(1.0, timeout_seconds / 10)),
            expected_ranks=range(ranks),
        )
        runtime.update({
            "pid": pid,
            "worker": worker,
            "outstanding": [],
            "watchdog": watchdog,
            "lock": asyncio.Lock(),
        })
        watchdog.start()
        return runtime

    async def serve(body: dict) -> tuple[dict, int]:
        """Run one control request against every rank, once.

        Both the owner's own route and a relayed request from another worker
        land here, so the schedulers see one request per rank either way.

        The two widths are different things and both are needed. ``ranks``
        and ``control_fanout`` are about *ranks*: one DEALER reaching every
        DP-attention leader, counted once per tp x dp rank. The election is
        about *workers*: only this process holds that DEALER. So a second
        tokenizer worker adds a relay, never a second fan-out.
        """
        state = ensure_runtime()
        try:
            (
                job, forward, forward_sha256, restore, recapture_roles,
            ) = parse_request(body)
            stock_forward = parse_stock_forward(body)
        except ValueError as error:
            return {"error": str(error)}, 400
        watchdog = state["watchdog"]
        watchdog.pause()
        tokenizers_paused = False
        schedulers_paused = False
        safe_to_resume = True
        file_lock = None
        response = {"success": False, "served_by": os.getpid()}
        status_code = 500
        try:
            async with state["lock"]:
                file_lock = await _acquire_file_lock(
                    output_dir / "control" / "hot-reload.lock",
                    REPLY_TIMEOUT_S,
                )
                outstanding = state["outstanding"]

                async def scheduler_lifecycle(method: str, attempt: str):
                    """Call pause/continue on every addressed scheduler root."""
                    reply = await _await_rpc(
                        state["worker"],
                        {
                            "method": method,
                            "parameters": {},
                            "attempt": f"{attempt}:{method}",
                            "fanout": control_fanout,
                        },
                        outstanding,
                    )
                    replies = _rpc_replies(reply, control_fanout)
                    failed = [
                        index for index, item in enumerate(replies)
                        if item is None
                        or not getattr(item, "success", False)
                    ]
                    if len(replies) != control_fanout or failed:
                        detail = "; ".join(
                            getattr(replies[index], "message", "")
                            for index in failed
                            if index < len(replies)
                        )
                        raise ControlDeliveryError(
                            f"{method} did not reach and succeed on every "
                            f"scheduler root; failed replies: {failed}"
                            + (f": {detail}" if detail else ""))
                    return replies

                if outstanding:
                    response["error"] = (
                        f"attempt {outstanding[0]} never replied; "
                        "restart the server")
                    status_code = 503
                else:
                    attempt = uuid.uuid4().hex
                    response.update(
                        attempt=attempt,
                        expected_ranks=list(range(ranks)),
                        rank_count=ranks,
                        leader_count=leaders,
                        control_fanout=control_fanout,
                    )
                    _write_record(
                        output_dir / "control" / "active-attempt.json",
                        {"job": job, "attempt": attempt},
                    )
                    get_global_state = compat.global_state()
                    PauseGenerationReqInput = compat.pause_request()
                    tokenizer_manager = get_global_state().tokenizer_manager
                    if tokenizers == 1:
                        pause_mode = _require_collective_swap_pause_mode(
                            COLLECTIVE_SWAP_PAUSE_MODE)
                        tokenizers_paused = True
                        # Verified in image bc9c6e337f99: a single
                        # TokenizerManager's pause_generation dispatches to
                        # schedulers only when mode != "abort"
                        # (tokenizer_manager.py ~2280). Abort therefore
                        # leaves event_loop_normal/event_loop_overlap
                        # running through the hooked on_idle path. In_place
                        # and retract take the _engine_paused branch
                        # (scheduler.py ~1984/~2029), which skips run_batch
                        # and on_idle; the guard above refuses those modes.
                        await tokenizer_manager.pause_generation(
                            PauseGenerationReqInput(mode=pause_mode))
                    # With several tokenizer workers the pause is a
                    # broadcast through a lazy PUSH mapping that can stall
                    # on one worker (#3043); hot reload only needs every
                    # scheduler stopped between batches, so the schedulers
                    # are paused directly below instead.
                    scheduler_drain = await _wait_for_scheduler_drain(
                        output_dir=output_dir,
                        ranks=ranks,
                        timeout_seconds=DRAIN_TIMEOUT_S,
                    )
                    response["scheduler_drain"] = scheduler_drain
                    # Drained is not the same as stopped. The gauges
                    # say no request is running or queued; this says
                    # no rank is still inside a step, read from the
                    # files so it costs no collective of its own. A
                    # collective issued while one rank is mid-forward
                    # is exactly what wedged r22, and the swap below
                    # is a collective on every rank.
                    response["quiesced"] = verify_quiesced(
                        output_dir, range(ranks))
                    if tokenizers > 1:
                        await scheduler_lifecycle(
                            SCHEDULER_PAUSE_RPC_METHOD, attempt)
                        schedulers_paused = True
                        response["scheduler_pause"] = {
                            "method": SCHEDULER_PAUSE_RPC_METHOD,
                            "mode": SCHEDULER_PAUSE_MODE,
                        }
                    # Phase one of the swap. The commit below is a real
                    # collective -- it rebuilds graphs on every rank --
                    # so no rank may receive it until every rank has
                    # said it is ready for one. The acks ride the step
                    # loop's own progress record, so phase one issues
                    # no collective of its own; a missing ack refuses
                    # before anything is sent, leaving every rank
                    # outside the barrier and the engine usable.
                    response["prepared"] = await_prepared(
                        output_dir, range(ranks), attempt)
                    # Taken before the send, because the gate below
                    # asks whether each rank moved *past* where it was
                    # when the collective request went out.
                    progress_baseline = read_forward_progress(
                        output_dir, range(ranks))
                    progress_acknowledged_ns = None
                    swap_sent_ns = time.monotonic_ns()
                    try:
                        parameters = {
                            "restore": restore,
                            "job": job,
                            "attempt": attempt,
                        }
                        if forward is not None:
                            parameters["forward"] = forward
                            parameters["forward_sha256"] = (
                                forward_sha256)
                        if stock_forward:
                            parameters["stock_forward"] = True
                        if recapture_roles is not None:
                            parameters["recapture_roles"] = json.dumps(
                                recapture_roles)
                        reply = await _await_rpc(
                            state["worker"],
                            {
                                "method": RPC_METHOD,
                                "parameters": parameters,
                                "attempt": attempt,
                                "fanout": control_fanout,
                            },
                            outstanding,
                        )
                        progress_acknowledged_ns = time.monotonic_ns()
                    except ControlDeliveryError:
                        # Let the untrusted arm answer this one. Caught
                        # here it became "no reply within 600 s" with a
                        # 504, which loses the named rank and the poll
                        # id -- the only evidence that says which rank
                        # missed the request -- and reads as the engine
                        # having been too slow rather than as a delivery
                        # that never happened.
                        raise
                    except BaseException as error:
                        safe_to_resume = False
                        response["safe_to_resume"] = False
                        response["untrusted"] = True
                        response["error"] = repr(error)
                        status_code = UNTRUSTED_STATUS
                        reply = None
                    replies = _rpc_replies(reply, control_fanout)
                    records, missing = collect_ranks(
                        output_dir / job / attempt, ranks)
                    response.update(
                        ranks=records,
                        missing_ranks=missing,
                    )
                    refused = {
                        str(rank): str(reason)
                        for record in records
                        for rank, reason in (
                            record.get("ranks_failed") or {}).items()
                    }
                    if refused:
                        response["error"] = (
                            "rank group failed: " + "; ".join(
                                f"rank {rank}: {reason}"
                                for rank, reason in sorted(
                                    refused.items())))
                        # Only a prepare-stage failure happened before
                        # the collective swap; any later failure leaves
                        # a baseline nobody can name.
                        if not missing and all(
                                str(record.get("status", "")).startswith(
                                    "prepare ")
                                for record in records
                                if record.get("ranks_failed")):
                            response["safe_to_resume"] = True
                            safe_to_resume = True
                    if reply is None or any(
                            item is None for item in replies):
                        safe_to_resume = False
                        response["safe_to_resume"] = False
                        response["untrusted"] = True
                        waited_s = (
                            time.monotonic_ns() - swap_sent_ns) / 1e9
                        response["waited_seconds"] = round(waited_s, 3)
                        missing_reply = _no_reply_error(
                            output_dir, range(ranks), waited_s)
                        # An error already set here is the raise that
                        # caused the missing reply, which says more
                        # than the absence does. It is kept and this
                        # is recorded beside it.
                        if response.get("error"):
                            response["missing_reply"] = missing_reply
                        else:
                            response["error"] = missing_reply
                        status_code = UNTRUSTED_STATUS
                    else:
                        messages = [
                            item.message for item in replies
                            if item.message
                        ]
                        success = (
                            len(replies) == control_fanout
                            and all(item.success for item in replies)
                        )
                        response.update(
                            success=success,
                            message="; ".join(messages),
                        )
                        ok = (
                            response["success"] is True
                            and not missing
                            and len(records) == ranks
                            and all(
                                record.get("status") == "reloaded"
                                and record.get("adopted")
                                == record.get("modules")
                                for record in records
                            )
                        )
                        status_code = 200 if ok else 409
                        left = _process_state_left(records)
                        if left:
                            # The undo could not return torch's flags or
                            # the parameters the candidate's file moved,
                            # so the previous forward is not what serves.
                            response["process_state_left"] = left
                            response["untrusted"] = True
                            response["safe_to_resume"] = False
                            safe_to_resume = False
                            status_code = UNTRUSTED_STATUS
                        if ok:
                            if schedulers_paused:
                                await scheduler_lifecycle(
                                    SCHEDULER_CONTINUE_RPC_METHOD,
                                    attempt,
                                )
                                schedulers_paused = False
                                response["schedulers_resumed"] = True
                            # Every rank answered and adopted, but a
                            # reply only proves the rank left the RPC
                            # method -- not that it left
                            # handle_rpc_request's barrier, which is
                            # outside that method's try. r21 wedged
                            # exactly there, and only the traffic
                            # client's 900 s timeout noticed. Require
                            # each rank to step again before this
                            # engine is handed back as healthy.
                            response["progress_gate"] = (
                                await _gate_on_forward_progress(
                                    state["worker"],
                                    outstanding,
                                    output_dir=output_dir,
                                    ranks=ranks,
                                    control_fanout=control_fanout,
                                    baseline=progress_baseline,
                                    acknowledged_after_ns=(
                                        progress_acknowledged_ns),
                                    timeout_seconds=(
                                        PROGRESS_GATE_TIMEOUT_S),
                                )
                            )
        except ControlRefusal as error:
            # A clean refusal happens before any scheduler receives the
            # collective. Every rank is outside handle_rpc_request's
            # barrier, so this is the candidate's 409 and generation can be
            # resumed in the ``finally`` below.
            response["error"] = str(error)
            response["safe_to_resume"] = True
            status_code = 409
        except ControlDeliveryError as error:
            # A plain ControlDeliveryError means the swap was attempted.
            # It may have reached some ranks before a send or reply failed,
            # so under #1708 this must not look like a candidate refusal:
            # answer a status the client cannot void and leave generation
            # stopped.
            response["success"] = False
            response["error"] = str(error)
            response["untrusted"] = True
            response["safe_to_resume"] = False
            # No rank was sent anything (#2263): the candidate is not
            # accountable and is read again on the rebooted engine.
            response["undelivered"] = isinstance(error, ControlUndelivered)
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
            # Left behind, every subsequent step would keep re-acking an
            # op that is over, and a later swap could read a stale ack as
            # permission to commit. The acks also expire on their own, so
            # this is belt and braces rather than the only guard.
            clear_prepare_request(output_dir)
            watchdog.resume()
            if tokenizers_paused and safe_to_resume:
                try:
                    get_global_state = compat.global_state()
                    ContinueGenerationReqInput = compat.continue_request()
                    await get_global_state().tokenizer_manager.continue_generation(
                        ContinueGenerationReqInput(torch_empty_cache=False))
                    response["tokenizers_resumed"] = True
                except BaseException as error:
                    response["tokenizers_resumed"] = False
                    response["resume_error"] = repr(error)
                    status_code = 500
            if schedulers_paused and safe_to_resume:
                try:
                    await scheduler_lifecycle(
                        SCHEDULER_CONTINUE_RPC_METHOD, attempt)
                    schedulers_paused = False
                    response["schedulers_resumed"] = True
                except BaseException as error:
                    response["success"] = False
                    response["schedulers_resumed"] = False
                    response["resume_error"] = repr(error)
                    response["safe_to_resume"] = False
                    response["untrusted"] = True
                    status_code = UNTRUSTED_STATUS
        return response, status_code

    compat.require_admin(ROUTE)

    @app.post(ROUTE)
    async def nexusprof_hot_reload(body: dict = Body(...)):
        start_relay_listener()
        answer, status = await serve(body)
        return ORJSONResponse(answer, status_code=status)

    started = threading.Event()

    def start_relay_listener() -> None:
        """Bind ``relay.sock`` on the loop that is serving this request.

        The listener has to hand relayed bodies to the loop that owns the
        asyncio lock inside ``serve``, so it cannot be started at mount
        time -- there is no loop yet. A startup hook is not an option
        either: the engine builds its app as ``FastAPI(lifespan=lifespan)``
        (``http_server.py:488``), and FastAPI 0.153 with Starlette 1.7
        ignores ``on_event`` once a lifespan is set, which would leave the
        socket unbound and every relayed reload waiting out its deadline.
        So the owner binds it here, on its first control request, which is
        by definition inside the right loop.
        """
        if started.is_set():
            return
        started.set()
        _serve_relayed_requests(
            serve, output_dir, relay_endpoint, asyncio.get_running_loop())

    # The mount itself may already be inside the serving loop: with several
    # tokenizer workers the engine builds TokenizerManager from inside
    # ``lifespan`` (through ``init_multi_tokenizer``), and that is the hook
    # this runs from. Binding now means a non-owner's very first reload has
    # somewhere to go, instead of waiting for the owner to be asked first.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        start_relay_listener()

    app._nexusprof_engine_control_mounted = ROUTE
