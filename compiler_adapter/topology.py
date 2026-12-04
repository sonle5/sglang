"""The engine's rank, DP and attention-DP topology."""

from __future__ import annotations

from .constants import ATTENTION_DP_TOPOLOGY
from .graphs import _draft_runners


def attention_dp_enabled(parallel) -> bool:
    """Read attention DP from either spelling exposed by the engine."""
    enabled = getattr(parallel, "attn_dp_enabled", None)
    if enabled is not None:
        return bool(enabled)
    return int(getattr(parallel, "attn_dp_size", 1)) > 1


def _published(parallel, name: str):
    """SGLang 1.0's published ``name`` (a Derived field), else None: older
    images lack it, and one not yet set raises on read."""
    try:
        return getattr(parallel, name, None)
    except AttributeError:
        return None


def global_rank_count(parallel) -> int:
    """Configured process count: SGLang's published ``launch_world_size``
    (each ``dp_size`` replica is its own WORLD of that width) times the
    replicas, as ``served_census.resolved_args`` counts ``world_size``
    (sonle5/nexus-compiler#503). Fallback for images that publish no
    ``launch_world_size`` (pre-1.0): its ``launch_world_size_of`` formula,
    with ``--enable-dp-attention`` ranks inside tp, not replicas."""
    width = _published(parallel, "launch_world_size")
    if width is not None:
        return int(width) * int(getattr(parallel, "dp_size", 1))
    attention = bool(getattr(parallel, "enable_dp_attention", False)) and (
        int(getattr(parallel, "attn_dp_size", None) or 1) <= 1
    )
    return (
        int(getattr(parallel, "ep_join_rank_offset", 0))
        + int(getattr(parallel, "tp_size", 1)) * int(getattr(parallel, "pp_size", 1))
    ) * (1 if attention else int(getattr(parallel, "dp_size", 1)))


def check_world(parallel, rank: int, width: int) -> None:
    """Fail the boot loud when the WORLD this scheduler joined is not the
    one SGLang published (``launch_world_size``, ``launch_world_rank``):
    the rank count the control route waits on would be wrong (#503).
    Images that publish neither are not checked."""
    for name, seen in (("launch_world_size", width), ("launch_world_rank", rank)):
        published = _published(parallel, name)
        if published is not None and int(published) != seen:
            raise RuntimeError(
                f"SGLang published {name}={published}, but this scheduler's "
                f"WORLD group has {seen}; engine control cannot count its "
                "ranks"
            )


def global_dp_size(parallel) -> int:
    """The run-wide scheduler count, not one scheduler's local view."""
    count = getattr(parallel, "num_dp_ranks", None)
    if count is None:
        count = int(getattr(parallel, "dp_size", 1)) * int(
            getattr(parallel, "attn_dp_size", 1)
        )
    return int(count)


def dp_leader_rank(parallel) -> int:
    """Global rank of this attention-DP leader: the first WORLD rank of
    SGLang's published ``attn_tp_group`` (one WORLD holds every attention-
    DP rank), else of ``tp_group`` offset by its ``dp_rank`` replica's
    ``launch_world_size`` (#503). Fallback for images that publish neither
    (pre-1.0): the arithmetic below."""
    attention = attention_dp_enabled(parallel)
    group = _published(parallel, "attn_tp_group" if attention else "tp_group")
    width = _published(parallel, "launch_world_size")
    if group is not None and width is not None:
        if attention:
            # SGLang builds one attn_tp_group per (attention-DP, CP) pair;
            # its leader is attn_tp_rank == attn_cp_rank == 0, the first
            # group of this attention-DP rank.
            return int(group.first_rank) - (
                int(getattr(parallel, "attn_cp_rank", 0) or 0)
                * int(getattr(parallel, "attn_tp_size", 1) or 1)
            )
        replica = int(getattr(parallel, "dp_rank", None) or 0)
        return replica * int(width) + int(group.first_rank)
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
        0 if dp_rank is None else int(dp_rank) * int(getattr(parallel, "tp_size", 1))
    )
    tp_rank = int(getattr(parallel, "tp_rank", 0))
    attn_tp_rank = int(getattr(parallel, "attn_tp_rank", 0))
    return replica_offset + tp_rank - attn_tp_rank


def engine_topology(scheduler, parallel, *, tokenizer_workers: int) -> dict:
    """The leader/rank contract written into every reload record."""
    a2 = attention_dp_enabled(parallel)
    local_control = bool(
        getattr(parallel, "enable_dp_attention_local_control_broadcast", False)
    )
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
    }

