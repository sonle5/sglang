"""Attention-DP groups pause at the same step (sonle5/sglang#29).

Under ``--enable-dp-attention-local-control-broadcast`` SGLang's DP
controller sends each control request to every DP group's leader on its own,
so the groups can take an in-place ``pause_generation`` in different
scheduler steps. Every event loop stops running the MLP-sync gather once its
group is paused, and a group that has not taken its pause yet waits in that
gather, so it never takes it.

The pause is agreed through the MLP-sync gather instead, as SGLang's
``DPShutdownVote`` carries a shutdown:

- ``PauseState.take_inputs`` holds a pause that finds the engine running,
  with every input after it, while the loop keeps scheduling and gathering;
  ``PauseState.may_launch`` lets a loop launch while that pause waits for
  the vote, which only a new batch's gather carries.
- The gather carries one more column, "this rank holds a pause", before its
  last column. The first gather in which every attention-DP rank holds one
  agrees on it, and every rank dispatches its pause at its next take, so all
  groups pause after the same step. A paused rank runs no gather, so a
  continue needs no vote.

A pause needs the vote only under local control broadcast with a gather
across the DP ranks (:func:`pause_needs_vote`), the same on every rank.
Without one, SGLang's own ``take_inputs`` and ``may_launch`` answer and the
gather carries no extra column.

This was sonle5/sglang#30 and #31 in SGLang's ``scheduler.py``,
``pause_state.py`` and ``dp_attn.py``; it moved here, installed by
:func:`compiler_adapter.plugin.install` on every boot, so this fork's SGLang
equals upstream's.
"""

from __future__ import annotations

import contextvars

from . import compat

_TAKE_INPUTS_TARGET = (
    "sglang.srt.managers.scheduler_components.pause_state.PauseState.take_inputs"
)
_MAY_LAUNCH_TARGET = (
    "sglang.srt.managers.scheduler_components.pause_state.PauseState.may_launch"
)
_INIT_DP_ATTN_TARGET = "sglang.srt.managers.scheduler.Scheduler.init_dp_attn_adapter"
_PREPARE_TARGET = (
    "sglang.srt.managers.scheduler_components.dp_attn."
    "SchedulerDPAttnAdapter.prepare_mlp_sync_batch"
)
_LOCAL_ROW_TARGET = (
    "sglang.srt.managers.scheduler_components.dp_attn."
    "MLPSyncBatchInfo._get_local_tensor"
)
_FALLBACK_ROW_TARGET = (
    "sglang.srt.managers.scheduler_components.dp_attn."
    "MLPSyncBatchInfo._get_fallback_tensor"
)
_ALL_GATHER_TARGET = (
    "sglang.srt.managers.scheduler_components.dp_attn.MLPSyncBatchInfo.all_gather"
)

#: The vote's column in an MLP-sync row: before the last column, which SGLang
#: reads as the last and puts new columns before.
VOTE_COLUMN = -2

#: Kept on SGLang's ``PauseState`` by each take: whether a held pause waits
#: for the vote, and whether a gather agreed on the pause held now.
_NEEDS_VOTE_ATTR = "_compiler_pause_needs_vote"
_AGREED_ATTR = "_compiler_pause_agreed"

# Each scheduler's attention-DP adapter, by id, with that scheduler's pause
# state. The adapter is kept, so its id stays its own.
_PAUSE_STATES: dict[int, tuple[object, object]] = {}


class PauseVote:
    """One gather's vote: whether this rank holds a pause (``local``) and
    whether every attention-DP rank does (``all``). A gather that gathered
    no rows (one DP rank) leaves ``all`` at ``local``."""

    __slots__ = ("local", "all")

    def __init__(self, local: bool) -> None:
        self.local = local
        self.all = local


# The vote of the gather in progress, from prepare_mlp_sync_batch to the rows
# it builds and reads; unset for a gather that carries none.
_VOTE: contextvars.ContextVar[PauseVote | None] = contextvars.ContextVar(
    "compiler_pause_vote", default=None
)


def pause_needs_vote() -> bool:
    """Whether a received pause waits until every attention-DP rank holds
    one: only local control broadcast lets the DP groups take it in
    different steps, and only a gather across the DP ranks carries the
    vote."""
    get_parallel, _ = compat.runtime_context()
    return compat.control_broadcast_local()() and not (
        compat.skip_scheduler_all_gather()(get_parallel().num_dp_ranks)
    )


def around_take_inputs(original, pause_state, received, *, stop_at_pause):
    """``PauseState.take_inputs``'s AROUND hook.

    Without a vote, SGLang's own. With one, a pause that finds the engine
    running stays held, with every input after it, until a gather agrees on
    it and, with ``stop_at_pause``, until the caller stops stopping at it. A
    pause that finds the engine paused has no step to wait for, so it goes:
    a paused rank runs no gather that could release it.
    """
    needs_vote = pause_needs_vote()
    setattr(pause_state, _NEEDS_VOTE_ATTR, needs_vote)
    if not needs_vote:
        setattr(pause_state, _AGREED_ATTR, False)
        return original(pause_state, received, stop_at_pause=stop_at_pause)
    pause, resume = compat.pause_request(), compat.continue_request()
    held = pause_state._held_inputs
    held.extend(received)
    agreed = getattr(pause_state, _AGREED_ATTR, False)
    paused = pause_state.paused
    num_to_dispatch = len(held)
    for index, request in enumerate(held):
        if isinstance(request, resume):
            paused = False
        elif isinstance(request, pause) and not paused:
            if stop_at_pause or not agreed:
                num_to_dispatch = index
                break
            # The agreement is spent: a later pause waits for its own vote.
            agreed = False
            paused = True
    to_dispatch = held[:num_to_dispatch]
    del held[:num_to_dispatch]
    # An agreement outlives a take only while its pause is still held.
    setattr(pause_state, _AGREED_ATTR, agreed and bool(held))
    return to_dispatch


def around_may_launch(original, pause_state) -> bool:
    """``PauseState.may_launch``'s AROUND hook: SGLang's answer, or yes while
    the held pause still waits for its vote. Once a gather agrees it is no,
    so no rank gathers again before it pauses (a pipeline stage drains its
    micro-batches first)."""
    return original(pause_state) or (
        not pause_state.paused
        and pause_state.holds_inputs()
        and getattr(pause_state, _NEEDS_VOTE_ATTR, False)
        and not getattr(pause_state, _AGREED_ATTR, False)
    )


def release_held_pause(pause_state) -> None:
    """Agree on the pause held now: it goes on the first take that no longer
    stops at it. With none held there is nothing to agree on, and a later
    pause waits for its own vote."""
    if pause_state.holds_inputs():
        setattr(pause_state, _AGREED_ATTR, True)


def after_init_dp_attn_adapter(result, scheduler, *args, **kwargs):
    """``Scheduler.init_dp_attn_adapter``'s AFTER hook: the adapter it built
    votes with this scheduler's pause state, which is built before it."""
    adapter = scheduler.dp_attn_adapter
    _PAUSE_STATES[id(adapter)] = (adapter, scheduler.pause_state)


def around_prepare_mlp_sync_batch(original, adapter, *args, **kwargs):
    """``SchedulerDPAttnAdapter.prepare_mlp_sync_batch``'s AROUND hook: where
    a pause needs the vote, the gather carries this rank's, and one in which
    every rank holds a pause agrees on it. An adapter no scheduler built
    (SGLang builds one per scheduler) carries none."""
    _, pause_state = _PAUSE_STATES.get(id(adapter), (None, None))
    if pause_state is None or not pause_needs_vote():
        return original(adapter, *args, **kwargs)
    vote = PauseVote(pause_state.holds_inputs())
    token = _VOTE.set(vote)
    try:
        batch = original(adapter, *args, **kwargs)
    finally:
        _VOTE.reset(token)
    if vote.all:
        release_held_pause(pause_state)
    return batch


def _with_vote(row, value: int):
    """``row`` with ``value`` at :data:`VOTE_COLUMN`."""
    torch = compat.torch()
    at = VOTE_COLUMN + 1
    return torch.cat((row[:at], torch.tensor([value], dtype=row.dtype), row[at:]))


def around_local_row(original, info, device, *args, **kwargs):
    """``MLPSyncBatchInfo._get_local_tensor``'s AROUND hook: in a vote, this
    rank's row with its vote, built on the host and moved once, as SGLang
    builds it."""
    vote = _VOTE.get()
    if vote is None:
        return original(info, device, *args, **kwargs)
    row = original(info, "cpu", *args, **kwargs)
    return _with_vote(row, int(vote.local)).to(device)


def around_fallback_row(original, info, device, *args, **kwargs):
    """``MLPSyncBatchInfo._get_fallback_tensor``'s AROUND hook: in a vote, an
    inactive slot's row, which holds up no pause."""
    if _VOTE.get() is None:
        return original(info, device, *args, **kwargs)
    return _with_vote(original(info, "cpu", *args, **kwargs), 1).to(device)


def after_all_gather(result, info, *args, **kwargs):
    """``MLPSyncBatchInfo.all_gather``'s AFTER hook: in a vote, whether every
    attention-DP rank holds a pause, read from each DP group's leading rank's
    row."""
    vote = _VOTE.get()
    if vote is not None:
        vote.all = bool(info.tp0_info_cpu[:, VOTE_COLUMN].min())


def install(HookRegistry, HookType) -> None:
    """Register the vote's hooks."""
    for target, hook, kind in (
        (_TAKE_INPUTS_TARGET, around_take_inputs, HookType.AROUND),
        (_MAY_LAUNCH_TARGET, around_may_launch, HookType.AROUND),
        (_INIT_DP_ATTN_TARGET, after_init_dp_attn_adapter, HookType.AFTER),
        (_PREPARE_TARGET, around_prepare_mlp_sync_batch, HookType.AROUND),
        (_LOCAL_ROW_TARGET, around_local_row, HookType.AROUND),
        (_FALLBACK_ROW_TARGET, around_fallback_row, HookType.AROUND),
        (_ALL_GATHER_TARGET, after_all_gather, HookType.AFTER),
    ):
        HookRegistry.register(target, hook, kind)
