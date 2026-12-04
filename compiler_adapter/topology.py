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
    """SGLang's published ``name``, read and never re-derived.

    This fork's ``Parallel`` declares ``launch_world_size``,
    ``launch_world_rank``, ``tp_group`` and ``attn_tp_group`` as Derived
    fields, and the adapter ships beside it, so a missing one means the
    engine drifted from the source this adapter was written against: fail
    the boot rather than count ranks some other way.
    """
    try:
        value = getattr(parallel, name, None)
    except AttributeError:
        value = None
    if value is None:
        raise RuntimeError(
            f"SGLang published no {name}; engine control reads it from "
            "SGLang and does not re-derive it"
        )
    return value


def global_rank_count(parallel) -> int:
    """Configured process count: SGLang's published ``launch_world_size``
    (each ``dp_size`` replica is its own WORLD of that width) times the
    replicas, as ``served_census.resolved_args`` counts ``world_size``
    (sonle5/nexus-compiler#503)."""
    return int(_published(parallel, "launch_world_size")) * int(
        getattr(parallel, "dp_size", 1)
    )


def check_world(parallel, rank: int, width: int) -> None:
    """Fail the boot loud when the WORLD this scheduler joined is not the
    one SGLang published (``launch_world_size``, ``launch_world_rank``):
    the rank count the control route waits on would be wrong (#503)."""
    for name, seen in (("launch_world_size", width), ("launch_world_rank", rank)):
        published = _published(parallel, name)
        if int(published) != seen:
            raise RuntimeError(
                f"SGLang published {name}={published}, but this scheduler's "
                f"WORLD group has {seen}; engine control cannot count its "
                "ranks"
            )


def global_rank(parallel, world_rank: int) -> int:
    """This scheduler's rank across every DP replica.

    Each ``dp_size`` replica builds its own WORLD (its own ``nccl_port``),
    so ``launch_world_rank`` restarts at 0 in every replica: offset it by
    the replica SGLang published as ``dp_rank``, the numbering
    :func:`global_rank_count` and :func:`dp_leader_rank` use. Under
    attention DP one WORLD holds every rank and ``dp_rank`` is the
    attention-DP rank, so there is no offset.
    """
    if attention_dp_enabled(parallel):
        return world_rank
    replica = int(getattr(parallel, "dp_rank", None) or 0)
    return replica * int(_published(parallel, "launch_world_size")) + world_rank


def global_dp_size(parallel) -> int:
    """The run-wide scheduler count, SGLang's published ``num_dp_ranks``."""
    return int(_published(parallel, "num_dp_ranks"))


def dp_leader_rank(parallel) -> int:
    """Global rank of this attention-DP leader: the first WORLD rank of
    SGLang's published ``attn_tp_group`` (one WORLD holds every attention-
    DP rank), else of ``tp_group`` offset by its ``dp_rank`` replica's
    ``launch_world_size`` (#503)."""
    attention = attention_dp_enabled(parallel)
    group = _published(parallel, "attn_tp_group" if attention else "tp_group")
    if attention:
        # SGLang builds one attn_tp_group per (attention-DP, CP) pair; its
        # leader is attn_tp_rank == attn_cp_rank == 0, the first group of
        # this attention-DP rank.
        return int(group.first_rank) - (
            int(getattr(parallel, "attn_cp_rank", 0) or 0)
            * int(getattr(parallel, "attn_tp_size", 1) or 1)
        )
    width = _published(parallel, "launch_world_size")
    replica = int(getattr(parallel, "dp_rank", None) or 0)
    return replica * int(width) + int(group.first_rank)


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

