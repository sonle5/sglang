"""Rank records, notes, request gauges and group failures."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .constants import RECAPTURE_SCHEMA, TRANSACTION_SCHEMA


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pending.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def _note(error: BaseException, note: str) -> None:
    """Attach ``note`` to ``error`` on every Python this plugin serves.

    ``BaseException.add_note`` is 3.11; the exact serving image runs
    3.10.12, where calling it raises ``AttributeError`` from inside the
    failure handler and replaces the real cause with a crash in the
    reporting. That is worst exactly where these notes matter: the stop
    path, where the note is the only record of whether the engine
    actually died.
    """
    try:
        error.add_note(note)
    except AttributeError:
        notes = getattr(error, "__notes__", None)
        if notes is None:
            error.__notes__ = notes = []
        notes.append(note)


def _queue_total(value) -> int:
    """Read the metric object's total without relying on its optional labels."""
    total = getattr(value, "total", value)
    if isinstance(total, bool) or not isinstance(total, int):
        raise RuntimeError(
            f"request gauge is not an integer: {total!r}")
    return total


def _request_gauges(scheduler) -> dict:
    """The exact scheduler gauges, plus direct state for stale-gauge checks."""
    metrics = getattr(scheduler, "metrics_reporter", None)
    stats = getattr(metrics, "stats", None)
    if stats is None:
        raise RuntimeError(
            "scheduler exposes no metrics_reporter.stats request gauges")
    running = _queue_total(stats.num_running_reqs)
    queued = _queue_total(stats.num_queue_reqs)
    running_batch = getattr(scheduler, "running_batch", None)
    direct_running = len(getattr(running_batch, "reqs", ()) or ())
    direct_queued = len(getattr(scheduler, "waiting_queue", ()) or ())
    if getattr(scheduler, "chunked_req", None) is not None:
        direct_running += 1
    idle = scheduler.is_fully_idle()
    return {
        "gauges": {
            "sglang:num_running_reqs": running,
            "sglang:num_queue_reqs": queued,
        },
        "direct": {
            "num_running_reqs": direct_running,
            "num_queue_reqs": direct_queued,
        },
        "idle": idle,
        "drained": (
            running == 0
            and queued == 0
            and direct_running == 0
            and direct_queued == 0
            and idle
        ),
    }


def _recapture_group_failures(
        statuses, topology: dict, *,
        recapture_roles: tuple[str, ...] = (),
        forward_installed: bool | None = None,
        forward_sha256: str | None = None,
) -> dict[int, str]:
    """Validate every rank's post-recapture fact after one group barrier."""
    failures = {}
    if not statuses:
        return {0: "no recapture status reached the group barrier"}
    for index, status in enumerate(statuses):
        reasons = []
        if not isinstance(status, dict):
            failures[index] = "malformed recapture status"
            continue
        if status.get("schema_version") != RECAPTURE_SCHEMA:
            reasons.append("wrong recapture status schema")
        if status.get("rank") != index:
            reasons.append(
                f"reported rank {status.get('rank')!r}, expected {index}")
        if status.get("topology") != topology:
            reasons.append("topology differs from the boot contract")
        expected_roles = list(recapture_roles)
        if status.get("recapture_roles") != expected_roles:
            reasons.append(
                "one rank reported a different recapture role scope")
        if status.get("recaptured") != expected_roles:
            reasons.append(
                "one rank did not recapture the declared roles")
        error = status.get("error")
        if error:
            reasons.append(str(error))
        if (
                forward_installed is not None
                and status.get("forward_installed") is not forward_installed
        ):
            reasons.append("forward pointer state differs across ranks")
        if (
                forward_sha256 is not None
                and status.get("forward_sha256") != forward_sha256
        ):
            reasons.append("forward digest differs across ranks")
        before = status.get("graphs_before") or {}
        after = status.get("graphs_after")
        if not error and not isinstance(after, dict):
            reasons.append("missing graph object identities")
        elif not error:
            for role in expected_roles:
                if after.get(role) is None:
                    reasons.append(f"{role} graph identity is missing")
                elif after[role] == before.get(role):
                    reasons.append(f"{role} graph was not replaced")
        if reasons:
            failures[index] = "; ".join(reasons)
    return failures


def _transaction_group_failures(
        statuses, *, stage: str, topology: dict,
        recapture_roles: tuple[str, ...] = (),
        leader_count: int = 1,
        forward_installed: bool | None = None,
        forward_sha256: str | None = None,
) -> dict[int, str]:
    """Validate one ordered all-rank barrier: stage, scope and forward."""
    failures = {}
    if not statuses:
        return {0: "no rank reached the group barrier"}
    for index, status in enumerate(statuses):
        reasons = []
        if not isinstance(status, dict):
            failures[index] = "malformed rank status"
            continue
        if status.get("schema_version") != TRANSACTION_SCHEMA:
            reasons.append("wrong transaction schema")
        if status.get("stage") != stage:
            reasons.append(
                f"reported stage {status.get('stage')!r}, expected {stage}")
        if status.get("rank") != index:
            reasons.append(
                f"reported rank {status.get('rank')!r}, expected {index}")
        if status.get("topology") != topology:
            reasons.append("topology differs from the boot contract")
        if status.get("recapture_roles") != list(recapture_roles):
            reasons.append(
                "one rank reported a different recapture role scope")
        if status.get("leader_count") != leader_count:
            reasons.append("one rank reported a different DP leader count")
        error = status.get("error")
        if error:
            reasons.append(str(error))
        if (
                forward_installed is not None
                and status.get("forward_installed") is not forward_installed
        ):
            reasons.append("forward pointer state differs across ranks")
        if (
                forward_sha256 is not None
                and status.get("forward_sha256") != forward_sha256
        ):
            reasons.append("forward digest differs across ranks")
        if reasons:
            failures[index] = "; ".join(reasons)
    return failures
