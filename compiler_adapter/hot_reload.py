"""One rank's hot reload: swap, recapture, restore."""

from __future__ import annotations

import functools
import os
import time
from pathlib import Path
from typing import Callable

from .constants import (
    ACTIVE_JOB_ENV,
    BASELINE_FORWARD_ATTR,
    MODULES_ENV,
    RECAPTURE_SCHEMA,
    SCHEMA_VERSION,
    TRANSACTION_SCHEMA,
)
from .errors import Refused
from .forward import (
    _boot_state,
    _exec_forward,
    _forward_installed,
    _forward_model,
    _forward_swap_active,
    _prepare_forward,
    _restore_forward,
    _return_to,
    _stock_forward,
    _swap_forward,
)
from .graphs import _graph_ids, _recapture_engine, _resolve_recapture_roles
from .kv_pool import _assert_kv_pools_preserved, kv_pool_snapshot
from .process_state import (
    check_layout,
    check_restored,
    drift,
    fingerprint,
    take_reference,
)
from .records import (
    _note,
    _recapture_group_failures,
    _transaction_group_failures,
    _write_record,
)
from .stop import DEFAULT_STOP_DEADLINE_S, _stop_confirmed


def hot_reload(
    scheduler,
    *,
    job: str,
    attempt: str,
    output_dir,
    allowed: tuple[str, ...],
    rank: int,
    gather: Callable[[object], list],
    stop_engine: Callable[[], None],
    forward: str | None = None,
    forward_sha256: str | None = None,
    stock_forward: bool = False,
    restore: bool = False,
    recapture_roles: tuple[str, ...] | None = None,
    leader_rank: int = 0,
    leader_count: int = 1,
    tp_rank: int | None = None,
    attn_tp_rank: int | None = None,
    stop_pid: int | None = None,
    stop_deadline_seconds: float = DEFAULT_STOP_DEADLINE_S,
    topology: dict | None = None,
    pre_error: BaseException | None = None,
    _write: Callable[[object, dict], None] | None = None,
    _alive: Callable[[], bool] | None = None,
    _escalate: Callable[[], None] | None = None,
    _kill: Callable[[int, int], None] | None = None,
) -> dict:
    """Swap ``model.forward`` on every rank together, then recapture.

    ``gather`` returns every rank's value; ranks call it in the same
    order. Raises on this rank when any rank refused or failed, after
    every rank has undone its swap. Stops the engine when recapture
    fails, since half-recaptured graphs cannot be undone.

    ``stock_forward`` installs the loaded model class's own forward as the
    candidate (see :func:`_stock_forward`); ``restore`` puts the boot
    forward back. A failed recapture writes its record before it stops,
    and the stop is confirmed rather than assumed; see
    :func:`_stop_confirmed`.

    ``pre_error`` is a failure from before this call (the RPC record, the
    wait for the launched forward). It fails the prepare stage through the
    same gathers as any other refusal, so this rank's peers are never left
    waiting in a gather it skipped.
    """
    record = {
        "schema_version": SCHEMA_VERSION,
        "job": job,
        "attempt": attempt,
        "rank": rank,
        "pid": os.getpid(),
        "modules": {},
        "adopted": {},
        "forward": None,
        "recapture_roles": [],
        "recaptured": [],
        "leader_rank": leader_rank,
        "leader_count": leader_count,
        "tp_rank": rank if tp_rank is None else tp_rank,
        "attn_tp_rank": (rank - leader_rank if attn_tp_rank is None else attn_tp_rank),
        "topology": topology or {"kind": "single_rank"},
        "seconds": {},
    }
    path = Path(output_dir) / job / attempt / f"rank-{rank}.json"
    recapture_failed = False
    write = _write_record if _write is None else _write
    forward_restore = restore and _forward_swap_active(scheduler)
    if restore and not forward_restore:
        # Nothing was swapped since boot, so the engine already serves its
        # baseline. Every rank decides alike from its own model, so no rank
        # enters a collective the others skip.
        if pre_error is not None:
            raise pre_error
        record.update(
            status="reloaded",
            restore=True,
            baseline=True,
            seconds={"swap": 0.0, "recapture": 0.0, "recapture_by_role": {}},
        )
        os.environ[ACTIVE_JOB_ENV] = job
        write(path, record)
        return record

    forward_prepared = None

    def expected_forward(stage: str):
        installed = (
            None
            if stage == "prepare"
            else True
            if forward_prepared is not None
            else False
            if forward_restore
            else None
        )
        digest = None if forward_prepared is None else forward_prepared["sha256"]
        return installed, digest

    def agree(stage: str, roles: tuple[str, ...], error: BaseException | None) -> list:
        if error is not None:
            record[f"{stage}_error"] = repr(error)
            write(path, record)
        statuses = gather(
            {
                "schema_version": TRANSACTION_SCHEMA,
                "stage": stage,
                "rank": rank,
                "leader_rank": leader_rank,
                "leader_count": leader_count,
                "recapture_roles": list(roles),
                "topology": record["topology"],
                "error": None if error is None else repr(error),
                "forward_installed": _forward_installed(scheduler),
                "forward_sha256": (
                    None
                    if record.get("forward") is None
                    else record["forward"].get("sha256")
                ),
            }
        )
        installed, digest = expected_forward(stage)
        failed = _transaction_group_failures(
            statuses,
            stage=stage,
            topology=record["topology"],
            recapture_roles=roles,
            leader_count=leader_count,
            forward_installed=installed,
            forward_sha256=digest,
        )
        record[f"{stage}_group"] = statuses
        if failed:
            record.update(status=f"{stage} failed", ranks_failed=failed)
            raise RuntimeError(f"{stage} failed on ranks {failed}")
        return statuses

    roles = ()
    try:
        if pre_error is not None:
            raise pre_error
        roles = _resolve_recapture_roles(scheduler, recapture_roles)
        record["recapture_roles"] = list(roles)
        if (forward is not None or stock_forward) and not allowed:
            raise Refused(
                f"forward swaps require {MODULES_ENV} to opt in with at "
                "least one module prefix"
            )
        forward_prepared = (
            _stock_forward(_forward_model(scheduler))
            if stock_forward
            else None
            if forward is None
            else _prepare_forward(output_dir, forward, forward_sha256)
        )
        error = None
    except Exception as caught:
        error = caught
    if error is None and forward_prepared is not None:
        record["forward"] = {key: forward_prepared[key] for key in ("path", "sha256")}
    record["restore"] = restore
    try:
        agree("prepare", roles, error)
        started = time.perf_counter()
        undo, error, reference = [], None, None
        try:
            if forward_prepared is not None:
                model = _forward_model(scheduler)
                boot = _boot_state(model)
                undo.append(functools.partial(_return_to, boot))
                reference = take_reference(model, undo)
                candidate = (
                    forward_prepared["candidate"]
                    if stock_forward
                    else _exec_forward(
                        forward_prepared, job=job, attempt=attempt, rank=rank
                    )
                )
                _swap_forward(model, candidate, undo, boot)
                record["forward"]["installed"] = True
                check_layout(model, reference)
            elif forward_restore:
                model = _forward_model(scheduler)
                returned = _restore_forward(model, undo)
                changed, kept = returned or (None, None)
                record["forward"] = {
                    "restored": True,
                    "baseline_forward_attr": BASELINE_FORWARD_ATTR,
                    "boot_state_returned": changed,
                    "boot_state_kept": kept,
                }
                checked = check_restored(model, undo)
                reference, process_kept = checked or (None, None)
                record["forward"]["process_state_kept"] = process_kept
        except BaseException as caught:
            error = caught
        try:
            agree("swap", roles, error)
        except BaseException as caught:
            for step in reversed(undo):
                try:
                    step()
                except BaseException as undo_error:
                    _note(caught, f"undo failed: {undo_error!r}")
            if forward_prepared is not None and reference is not None:
                # The undo returns the boot state, not torch's flags or a
                # parameter the candidate's file moved; name what it left.
                try:
                    left, _ = drift(reference, fingerprint(model))
                except Exception as unreadable:
                    left = [f"unreadable: {unreadable!r}"]
                if left:
                    record["process_state_left"] = left
                    _note(caught, f"process state left: {left}")
            raise
        swapped = time.perf_counter()
        graphs_before = _graph_ids(scheduler)
        role_seconds = {}
        try:
            kv_pools_before = kv_pool_snapshot(scheduler)
            recaptured, phases = _recapture_engine(
                scheduler, record["topology"], roles, role_seconds=role_seconds
            )
            kv_pools_after = kv_pool_snapshot(scheduler)
            record["kv_pools"] = {"before": kv_pools_before, "after": kv_pools_after}
            _assert_kv_pools_preserved(kv_pools_before, kv_pools_after)
            if reference is not None:
                check_layout(_forward_model(scheduler), reference)
            record["recaptured"] = recaptured
            record["recapture_phases"] = phases
            graphs_after = _graph_ids(scheduler)
            recapture_error = None
        except BaseException as caught:
            recapture_error = caught
            graphs_after = None
        installed, digest = expected_forward("recapture")
        statuses = gather(
            {
                "schema_version": RECAPTURE_SCHEMA,
                "rank": rank,
                "topology": record["topology"],
                "recapture_roles": list(roles),
                "recaptured": record["recaptured"],
                "error": (None if recapture_error is None else repr(recapture_error)),
                "graphs_before": graphs_before,
                "graphs_after": graphs_after,
                "forward_installed": _forward_installed(scheduler),
                "forward_sha256": (
                    None
                    if record.get("forward") is None
                    else record["forward"].get("sha256")
                ),
            }
        )
        group_failures = _recapture_group_failures(
            statuses,
            record["topology"],
            recapture_roles=roles,
            forward_installed=installed,
            forward_sha256=digest,
        )
        record["recapture_group"] = statuses
        if group_failures:
            record.update(
                status="recapture failed; engine stopped",
                reason=repr(group_failures),
                ranks_failed=group_failures,
            )
            recapture_failed = True
            failure = RuntimeError(
                f"recapture failed on the rank group: {group_failures}"
            )
            # Written before the stop: the stop signals the process that
            # owns this one, so a record left until ``finally`` races the
            # teardown it describes.
            try:
                write(path, record)
            except Exception as write_error:
                _note(failure, f"record write failed: {write_error!r}")
            # Every rank writes before any rank stops the parent they share.
            try:
                gather({"stage": "recapture_failed", "rank": rank})
            except BaseException as barrier_error:
                _note(failure, f"pre-stop barrier failed: {barrier_error!r}")
            record["stop"] = _stop_confirmed(
                stop_engine,
                pid=stop_pid,
                deadline_seconds=stop_deadline_seconds,
                alive=_alive,
                escalate=_escalate,
                kill=_kill,
            )
            if not record["stop"]["confirmed"]:
                _note(failure, f"engine stop was not confirmed: {record['stop']!r}")
            try:
                write(path, record)
            except Exception as write_error:
                _note(failure, f"record write failed: {write_error!r}")
            raise failure
        record["seconds"] = {
            "swap": swapped - started,
            "recapture": time.perf_counter() - swapped,
            "recapture_by_role": role_seconds,
        }
        os.environ[ACTIVE_JOB_ENV] = job
        record["status"] = "reloaded"
        return record
    finally:
        if not recapture_failed:
            write(path, record)
