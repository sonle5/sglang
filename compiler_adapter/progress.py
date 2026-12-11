"""Forward progress, the prepare handshake and the quiesce check."""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path

from .constants import (
    _PREPARE_CACHE_ATTR,
    _PREPARE_REQUEST_NAME,
    _PROGRESS_WRITER_FLAG,
    PREPARE_POLL_S,
    PREPARE_TIMEOUT_S,
    PREPARE_TTL_S,
    PROGRESS_INTERVAL_S,
    QUIESCE_SETTLE_S,
)
from .errors import ControlRefusal
from .records import _request_gauges, _write_record


def install_forward_progress_writer(
    scheduler,
    *,
    output_dir,
    rank: int,
    pid: int,
) -> None:
    """Have the scheduler record its own counter, from its own step loop.

    This exists because asking was unsafe. The counter used to be collected
    by a control RPC, and every control RPC ends in
    ``handle_rpc_request``'s ``barrier(tp_group.cpu_group)`` -- which under
    attention-DP spans both DP leaders, and which sits outside that
    method's own ``try``. r22 lost a boot to it: a probe reached DP0 only,
    DP0 entered the barrier alone while DP1 was inside ``dp_attn
    .all_gather`` for a batch-64 warmup on the same group, and neither
    collective could ever clear.

    ``forward_ct`` is rank-local, so no collective is needed to read it.
    Writing it from the step itself is also stronger evidence than a reply:
    a reply proves the RPC thread ran, while this proves the step loop
    advanced, which is the thing a liveness check is actually asking about.
    """
    if getattr(scheduler, _PROGRESS_WRITER_FLAG, False):
        return
    # sonle5/sglang#37: the hooks below fire on every step and every empty
    # loop, about 1,100 times a second on an idle engine, and on a node
    # that mounts the run root over NFS every rewrite is a network round
    # trip. A record whose idle, paused and prepare op are unchanged is
    # rewritten at most every PROGRESS_INTERVAL_S; a change is written at
    # once.
    interval_ns = int(PROGRESS_INTERVAL_S * 1e9)
    written = {}

    def write_progress():
        try:
            now = time.monotonic_ns()
            # SGLang's own pause flag, as this scheduler holds it. The
            # tokenizer's pause_generation returns once the request is
            # sent, not once the schedulers took it, so this is how the
            # route knows.
            paused = scheduler.pause_state.paused is True
            # An ack counts only from a paused rank (read_prepared), so the
            # request is checked only then, never on a serving step.
            prepare = _pending_prepare(scheduler, output_dir) if paused else None
            state = (scheduler.is_fully_idle(), paused, prepare and prepare["op"])
            if state == written.get("state") and now - written["ns"] < interval_ns:
                return
            _write_step_progress(
                scheduler,
                output_dir=output_dir,
                rank=rank,
                pid=pid,
                idle=state[0],
                paused=paused,
                prepare=prepare,
            )
            written.update(state=state, ns=now)
        except Exception:
            # Never let evidence-keeping break the serving path.
            pass

    original = getattr(scheduler, "run_batch", None)
    if original is not None:

        @functools.wraps(original)
        def run_batch(*args, **kwargs):
            try:
                return original(*args, **kwargs)
            finally:
                # In ``finally`` so a step that raises still reports: a
                # crash loop is liveness evidence too, and hiding it would
                # let the watchdog read a crashing engine as a wedged one.
                write_progress()

        scheduler.run_batch = run_batch

    # The idle pass matters as much as the busy one. ``run_batch`` records
    # ``is_fully_idle()`` as observed *during* the step, which is always
    # False, so a scheduler that stops getting work would keep its last
    # record saying "stepping" forever -- and quiesce, which refuses a
    # non-idle rank, could then never let a swap through. r22's rank 0
    # record shows exactly that shape: forward_ct 9, idle false, written
    # inside the step it was running. SGLang calls on_idle() on every loop
    # iteration that found no batch, so hooking it is what makes "quiet"
    # observable.
    idle_hook = getattr(scheduler, "on_idle", None)
    if idle_hook is not None:

        @functools.wraps(idle_hook)
        def on_idle(*args, **kwargs):
            try:
                return idle_hook(*args, **kwargs)
            finally:
                write_progress()

        scheduler.on_idle = on_idle

    # The route pauses in_place. A paused loop runs no batch, and whether it
    # still reaches on_idle() depends on the loop: the PP disaggregation
    # loops skip it while their queues hold requests, which an in_place
    # pause keeps. Every SGLang scheduler loop calls
    # increment_scheduler_iterations() once per pass, paused or not, so
    # write from there while SGLang's own pause_state says paused; that
    # keeps the quiesce check, the prepare ack and the watchdog live in
    # every loop, at no cost while generation runs.
    iteration_hook = getattr(scheduler, "increment_scheduler_iterations", None)
    if iteration_hook is not None:

        @functools.wraps(iteration_hook)
        def increment_scheduler_iterations(*args, **kwargs):
            try:
                return iteration_hook(*args, **kwargs)
            finally:
                if scheduler.pause_state.paused:
                    write_progress()

        scheduler.increment_scheduler_iterations = increment_scheduler_iterations
    setattr(scheduler, _PROGRESS_WRITER_FLAG, True)


def _write_step_progress(
    scheduler, *, output_dir, rank: int, pid: int, idle, paused: bool, prepare
):
    """One progress record, written by the rank itself."""
    record = {
        "schema_version": "compiler.forward_progress.v2",
        "rank": rank,
        "pid": pid,
        "forward_ct": scheduler.forward_ct,
        "idle": idle,
        "paused": paused,
        "monotonic_ns": time.monotonic_ns(),
        # run_batch increments forward_ct before dispatching the complete
        # worker call. Draft and target-verify work inside that call.
        "covers_draft_verify": True,
    }
    # The same record carries the gauges, so draining costs no collective
    # either. Drain used to sample them with GAUGE_RPC_METHOD, which is the
    # r22 hazard exactly: a collective issued *before* quiesce, i.e. while
    # requests are by definition still running. Reading them from the step
    # that produced them is also fresher than a reply, since the gauges a
    # reply reports were taken in the RPC thread after the step had moved.
    try:
        record.update(_request_gauges(scheduler))
    except Exception as error:
        # A tree that exposes no metrics_reporter.stats must not take the
        # progress record down with it: the counter is what the watchdog
        # and quiesce read, and losing it would read as a wedged engine.
        record["gauges_error"] = repr(error)
    if prepare is not None:
        record["prepared"] = prepare
    _write_record(Path(output_dir) / "progress" / f"rank-{rank}.json", record)


def request_prepare(output_dir, op: str) -> None:
    """Ask this rank to ack ``op`` from its step loop, not over an RPC.

    The ack is published by the next ``_write_step_progress``, i.e. by the
    step loop or the idle pass, so it never travels through
    ``handle_rpc_request`` and therefore never enters that method's
    ``barrier``. That is the whole point: a prepare sent over the control
    RPC would be the very collective it is supposed to make safe.
    """
    _write_record(
        Path(output_dir) / _PREPARE_REQUEST_NAME,
        {
            "schema_version": "compiler.prepare_request.v2",
            "op": str(op),
        },
    )


def _pending_prepare(scheduler, output_dir) -> dict | None:
    """This rank's ack for the op it was last asked to prepare."""
    path = Path(output_dir) / _PREPARE_REQUEST_NAME
    # Stat before read. This runs on every pass of a paused loop, so the
    # cheap check has to be the common one: the file is absent or
    # unchanged except in the moments around a swap.
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return None
    cached = getattr(scheduler, _PREPARE_CACHE_ATTR, None)
    if cached is not None and cached[0] == stamp:
        op = cached[1]
    else:
        try:
            op = json.loads(path.read_text()).get("op")
        except (OSError, ValueError):
            return None
        setattr(scheduler, _PREPARE_CACHE_ATTR, (stamp, op))
    if op is None:
        return None
    return {"op": str(op), "monotonic_ns": time.monotonic_ns()}


def read_prepared(
    output_dir, ranks, op: str, *, ttl_seconds: float = PREPARE_TTL_S
) -> dict:
    """Every rank's live prepare ack for ``op``, read from the files."""
    now = time.monotonic_ns()
    acked: dict[int, dict] = {}
    for rank in ranks:
        path = Path(output_dir) / "progress" / f"rank-{rank}.json"
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        prepared = record.get("prepared")
        if record.get("paused") is not True:
            # An ack from a step loop that is not paused promises nothing:
            # its next batch may enter a collective beside the commit.
            continue
        if not isinstance(prepared, dict) or prepared.get("op") != op:
            continue
        stamp = prepared.get("monotonic_ns")
        if not isinstance(stamp, int):
            continue
        if (now - stamp) > int(ttl_seconds * 1e9):
            # Expired. A rank that prepared long ago has kept stepping
            # since, so its promise says nothing about its state now.
            continue
        acked[rank] = prepared
    return acked


def sample_forward_progress(output_dir, ranks) -> tuple[dict, dict]:
    """Every rank's counter and idle flag, read from the files.

    The watchdog's whole sampling path. It cannot block, which is the
    second half of r22's lesson: the old sampler waited ``REPLY_TIMEOUT_S``
    (600 s) for an RPC reply before the watchdog's own 300 s deadline was
    ever consulted, so a watchdog that declared 300 s fired at 600 s.

    A rank that reports SGLang's pause is never idle here: an idle rank
    may stand still forever, but a paused one (say, an engine a swap left
    with a mixed forward) must be restored within the watchdog's deadline,
    whether or not it holds a batch.
    """
    counts: dict[int, int] = {}
    idle: dict[int, bool] = {}
    missing: list[int] = []
    for rank in ranks:
        path = Path(output_dir) / "progress" / f"rank-{rank}.json"
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise TimeoutError(
                f"forward-progress rank {rank} left no readable record: {path}: {error}"
            ) from error
        if (
            record.get("rank") != rank
            or not isinstance(record.get("forward_ct"), int)
            or isinstance(record.get("forward_ct"), bool)
            or not isinstance(record.get("idle"), bool)
        ):
            missing.append(rank)
            continue
        counts[rank] = record["forward_ct"]
        idle[rank] = record["idle"] and record.get("paused") is not True
    if missing:
        raise TimeoutError(f"forward-progress ranks {missing} left malformed records")
    return counts, idle


def verify_quiesced(
    output_dir,
    ranks,
    *,
    settle_seconds: float = QUIESCE_SETTLE_S,
    timeout_seconds: float = PREPARE_TIMEOUT_S,
    sleep=time.sleep,
) -> dict:
    """Refuse a collective control RPC unless every rank has stopped.

    Checked from the progress files, so this costs no collective of its
    own. Two reads, ``settle_seconds`` apart: a rank whose counter is still
    moving will enter its next DP collective -- which is exactly the peer
    state that turned r22's probe into a deadlock. Idle is not required:
    under SGLang's in_place pause a stopped rank keeps its batch, so
    ``is_fully_idle`` is False while the counter stands still.

    Every rank must first report SGLang's own pause flag: the tokenizer's
    ``pause_generation`` returns once the request is sent, so a counter
    that stood still for the settle could belong to a rank that has not
    yet received the pause. The flag rides the step loop's next pass, so
    the wait is bounded like the prepare ack's.

    Raises :class:`ControlRefusal`, naming the rank. Nothing has been sent,
    so the route answers 409, resumes generation, and keeps the engine.
    """
    ranks = tuple(ranks)
    deadline = time.monotonic() + timeout_seconds
    while True:
        unpaused = _unpaused(output_dir, ranks)
        if not unpaused:
            break
        if time.monotonic() >= deadline:
            raise ControlRefusal(
                f"rank {unpaused[0]} did not report SGLang's pause within "
                f"{timeout_seconds:.0f} s (ranks {unpaused} unpaused)"
            )
        sleep(PREPARE_POLL_S)
    first, _ = _quiesce_read(output_dir, ranks)
    sleep(settle_seconds)
    second, _ = _quiesce_read(output_dir, ranks)
    moved = [rank for rank in ranks if first.get(rank) != second.get(rank)]
    if moved:
        raise ControlRefusal(
            f"rank {moved[0]} advanced its forward counter while quiescing "
            f"(ranks {moved} moved), so the engine is still stepping"
        )
    unpaused = _unpaused(output_dir, ranks)
    if unpaused:
        raise ControlRefusal(
            f"rank {unpaused[0]} left SGLang's pause while quiescing "
            f"(ranks {unpaused} unpaused)"
        )
    return second


def _unpaused(output_dir, ranks) -> list[int]:
    """The ranks whose last progress record does not say paused."""
    unpaused = []
    for rank in ranks:
        path = Path(output_dir) / "progress" / f"rank-{rank}.json"
        try:
            paused = json.loads(path.read_text()).get("paused")
        except (OSError, ValueError):
            paused = None
        if paused is not True:
            unpaused.append(rank)
    return unpaused


def paused_ranks(output_dir, ranks) -> list[int]:
    """The ranks whose last progress record says SGLang holds them paused."""
    held = []
    for rank in ranks:
        path = Path(output_dir) / "progress" / f"rank-{rank}.json"
        try:
            paused = json.loads(path.read_text()).get("paused")
        except (OSError, ValueError):
            paused = None
        if paused is True:
            held.append(rank)
    return held


def _quiesce_read(output_dir, ranks) -> tuple[dict, dict]:
    """Read the progress files, as a refusal rather than a timeout.

    ``sample_forward_progress`` raises ``TimeoutError`` because it serves
    the watchdog, for which an unreadable record means "this engine stopped
    reporting". On the swap path the same condition means "do not issue the
    collective", which is a :class:`ControlRefusal`: the engine is still
    usable, and the candidate is not charged.
    """
    try:
        return sample_forward_progress(output_dir, ranks)
    except TimeoutError as error:
        raise ControlRefusal(
            f"cannot confirm every rank is quiesced: {error}"
        ) from error


def await_prepared(
    output_dir,
    ranks,
    op: str,
    *,
    timeout_seconds: float = PREPARE_TIMEOUT_S,
    ttl_seconds: float = PREPARE_TTL_S,
    sleep=time.sleep,
) -> dict:
    """Phase one: every rank acks ``op`` from its step loop before any commit.

    This is what makes the commit safe to barrier on. The commit is a real
    collective -- it rebuilds graphs on every rank -- so a rank must not
    receive it unless its peers are also about to. An addressed send cannot
    give that: it can only report delivery *after* the receiving ranks are
    already committed to ``handle_rpc_request``'s barrier, which is why
    #1744's accounting could not prevent r22.

    Phase one costs no collective because the ack is published by the step
    loop into the rank's own progress file, never through an RPC. A rank
    that cannot ack is a refusal on a still-usable engine: nothing was
    sent, so no rank is in a barrier. Acks expire (``ttl_seconds``), so a
    commit that never followed cannot authorise a collective later.
    """
    ranks = tuple(ranks)
    request_prepare(output_dir, op)
    deadline = time.monotonic() + timeout_seconds
    while True:
        acked = read_prepared(output_dir, ranks, op, ttl_seconds=ttl_seconds)
        if set(acked) == set(ranks):
            return {"op": op, "prepared": sorted(acked)}
        if time.monotonic() >= deadline:
            missing = [rank for rank in ranks if rank not in acked]
            raise ControlRefusal(
                f"ranks {missing} of {list(ranks)} did not acknowledge "
                f"prepare for {op} within {timeout_seconds:.0f} s; ranks "
                f"{sorted(acked)} did. Refusing to commit: no rank has "
                "been sent the collective, so the engine stays usable"
            )
        sleep(PREPARE_POLL_S)


def clear_prepare_request(output_dir) -> None:
    """Drop the prepare request once the commit has been sent or refused."""
    try:
        (Path(output_dir) / _PREPARE_REQUEST_NAME).unlink()
    except OSError:
        pass
