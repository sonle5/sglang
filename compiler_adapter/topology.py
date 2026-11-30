"""The engine's rank, DP and attention-DP topology."""
from __future__ import annotations

from .constants import ATTENTION_DP_TOPOLOGY, _PUBLISHING_PAUSE_MODES
from .errors import ControlRefusal
from .graphs import _draft_runners


def attention_dp_enabled(parallel) -> bool:
    """Read attention DP from either spelling exposed by the engine."""
    enabled = getattr(parallel, "attn_dp_enabled", None)
    if enabled is not None:
        return bool(enabled)
    return int(getattr(parallel, "attn_dp_size", 1)) > 1


def global_rank_count(parallel) -> int:
    """Configured process count across data, tensor and pipeline parallelism."""
    return (
        int(getattr(parallel, "dp_size", 1))
        * int(getattr(parallel, "tp_size", 1))
        * int(getattr(parallel, "pp_size", 1))
    )


def global_dp_size(parallel) -> int:
    """The run-wide scheduler count, not one scheduler's local view."""
    count = getattr(parallel, "num_dp_ranks", None)
    if count is None:
        count = (
            int(getattr(parallel, "dp_size", 1))
            * int(getattr(parallel, "attn_dp_size", 1))
        )
    return int(count)


def dp_leader_rank(parallel) -> int:
    """Global rank of this attention-DP leader."""
    if int(getattr(parallel, "attn_dp_size", 1)) > 1:
        # Under attention DP, SGLang's data-parallel controller overwrites
        # dp_rank with the attention-DP rank before spawning schedulers. It
        # is not a replica index, so it must not be scaled by tp_size.
        return (
            int(getattr(parallel, "attn_dp_rank", 0))
            * int(getattr(parallel, "attn_cp_size", 1))
            * int(getattr(parallel, "attn_tp_size", 1))
        )
    dp_rank = getattr(parallel, "dp_rank", None)
    replica_offset = (
        0 if dp_rank is None
        else int(dp_rank) * int(getattr(parallel, "tp_size", 1))
    )
    tp_rank = int(getattr(parallel, "tp_rank", 0))
    attn_tp_rank = int(getattr(parallel, "attn_tp_rank", 0))
    return replica_offset + tp_rank - attn_tp_rank


def engine_topology(
        scheduler, parallel, *, tokenizer_workers: int) -> dict:
    """The leader/rank contract written into every reload record."""
    a2 = attention_dp_enabled(parallel)
    local_control = bool(getattr(
        parallel, "enable_dp_attention_local_control_broadcast", False))
    return {
        "kind": ATTENTION_DP_TOPOLOGY if a2 else "single_rank",
        "global_rank_count": global_rank_count(parallel),
        "global_dp_size": global_dp_size(parallel),
        "tp_size": getattr(parallel, "tp_size", 1),
        "attn_tp_size": getattr(parallel, "attn_tp_size", 1),
        "attn_dp_size": getattr(parallel, "attn_dp_size", 1),
        "dp_size": getattr(parallel, "dp_size", 1),
        "pp_size": getattr(parallel, "pp_size", 1),
        "nnodes": getattr(parallel, "nnodes", 1),
        "tokenizer_worker_num": tokenizer_workers,
        "speculative": not scheduler.spec_algorithm.is_none(),
        "draft_runners": len(_draft_runners(scheduler)),
        "dp_attention_local_control_broadcast": local_control,
        "control_rpc_fanout": (
            getattr(parallel, "attn_dp_size", 1)
            if a2 and local_control else 1
        ),
    }


def _control_rpc_fanout(parallel) -> int:
    """RPC roots needed to make SGLang's own broadcast reach every rank."""
    if not attention_dp_enabled(parallel):
        return 1
    if getattr(
            parallel, "enable_dp_attention_local_control_broadcast", False):
        return getattr(parallel, "attn_dp_size", 1)
    return 1


def _require_collective_swap_pause_mode(mode: str) -> str:
    """Refuse a pause mode that would stop the scheduler publishing.

    In image bc9c6e337f99, ``TokenizerManager.pause_generation`` dispatches
    to schedulers only when ``mode != "abort"``. ``abort`` leaves the loop
    reaching the hooked ``on_idle``; ``in_place`` and ``retract`` take
    ``Scheduler.event_loop_*``'s ``_engine_paused`` branch, which skips
    both ``run_batch`` and ``on_idle``. The plugin also hooks that branch's
    ``_record_scheduler_state_for_paused_engine`` method where the tree has
    one, but the route itself deliberately stays on the mode verified to
    publish on every supported tree.
    """
    if mode not in _PUBLISHING_PAUSE_MODES:
        raise ControlRefusal(
            f"collective swap under pause mode {mode!r} is refused: in "
            "image bc9c6e337f99 that mode takes Scheduler._engine_paused, "
            "which skips run_batch and on_idle; only "
            f"modes {sorted(_PUBLISHING_PAUSE_MODES)!r} are verified to "
            "keep the "
            "forward-progress writer running")
    return mode
