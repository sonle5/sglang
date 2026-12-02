"""The KV-pool preservation check across a reload."""

from __future__ import annotations

from .graphs import _draft_runners


def _pool_record(pool) -> dict | None:
    if pool is None:
        return None
    data_ptr = getattr(pool, "data_ptr", None)
    pointer = None
    if callable(data_ptr):
        try:
            value = data_ptr()
        except (AttributeError, RuntimeError, TypeError):
            value = None
        if isinstance(value, int) and not isinstance(value, bool):
            pointer = value
    size = getattr(pool, "size", None)
    if isinstance(size, bool):
        size = None
    return {
        "object_id": id(pool),
        "data_ptr": pointer,
        "size": size,
    }


def kv_pool_snapshot(scheduler) -> dict:
    """Identity, backing pointer, and size of the target's and the first
    draft runner's KV pools."""
    target = scheduler.tp_worker.model_runner
    target_pool = getattr(target, "token_to_kv_pool", None)
    target_allocator = getattr(target, "token_to_kv_pool_allocator", None)
    drafts = _draft_runners(scheduler)
    draft_runner = drafts[0] if drafts else None
    draft_pool = (
        None
        if draft_runner is None
        else getattr(draft_runner, "token_to_kv_pool", None)
    )
    draft_allocator = (
        None
        if draft_runner is None
        else getattr(draft_runner, "token_to_kv_pool_allocator", None)
    )
    return {
        "target_pool": _pool_record(target_pool),
        "target_allocator": _pool_record(target_allocator),
        "draft_pool": _pool_record(draft_pool),
        "draft_allocator": _pool_record(draft_allocator),
        "shared_target_pool": (target_pool is not None and target_pool is draft_pool),
        "shared_target_allocator": (
            target_allocator is not None and target_allocator is draft_allocator
        ),
    }


def _assert_kv_pools_preserved(before: dict, after: dict) -> None:
    """Fail a recapture that replaces target or target-shared KV storage."""
    changed = []
    if after.get("target_pool") != before.get("target_pool"):
        changed.append("target KV pool")
    if after.get("target_allocator") != before.get("target_allocator"):
        changed.append("target KV allocator")
    if before.get("shared_target_pool"):
        draft = after.get("draft_pool")
        target = after.get("target_pool")
        if (
            draft is None
            or target is None
            or draft.get("object_id") != target.get("object_id")
            or draft.get("data_ptr") != target.get("data_ptr")
            or draft.get("size") != target.get("size")
        ):
            changed.append("shared target KV pool")
    if before.get("shared_target_allocator"):
        draft = after.get("draft_allocator")
        target = after.get("target_allocator")
        if (
            draft is None
            or target is None
            or draft.get("object_id") != target.get("object_id")
            or draft.get("size") != target.get("size")
        ):
            changed.append("shared target KV allocator")
    if changed:
        raise RuntimeError(
            "shared target KV pool changed during draft recapture: "
            + ", ".join(changed)
        )
