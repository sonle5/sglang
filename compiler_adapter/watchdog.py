"""The forward watchdog that stops an engine a swap left hung."""

from __future__ import annotations

import math
import os
import threading
import time

from .constants import (
    DEFAULT_WATCHDOG_SECONDS,
    FORWARD_WATCHDOG_SCHEMA,
    WATCHDOG_SECONDS_ENV,
)


class _ForwardWatchdog:
    """Stop the engine when no scheduler counter advances for a deadline."""

    def __init__(
        self,
        *,
        sample,
        record,
        stop_engine,
        timeout_seconds: float,
        poll_seconds: float,
        monotonic=time.monotonic,
        expected_ranks=(),
        busy=lambda: False,
    ):
        self._sample = sample
        self._busy = busy
        self._record = record
        self._stop_engine = stop_engine
        self._timeout_seconds = float(timeout_seconds)
        self._poll_seconds = float(poll_seconds)
        if self._timeout_seconds <= 0 or self._poll_seconds <= 0:
            raise ValueError("watchdog durations must be positive")
        self._monotonic = monotonic
        self._stop = threading.Event()
        self._pause_lock = threading.Lock()
        self._pause_count = 0
        self._thread = None
        self._last_counts = None
        self._last_idle = None
        self._last_progress_at = None
        self._fired = False
        self._expected_counts = {str(rank): None for rank in sorted(expected_ranks)}

    @staticmethod
    def _counts(counts) -> dict[str, int | None]:
        normalized = {}
        for rank, count in counts.items():
            rank = int(rank)
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError("forward_ct must be an integer")
            normalized[str(rank)] = count
        return dict(sorted(normalized.items(), key=lambda item: int(item[0])))

    @staticmethod
    def _idle(idle, ranks) -> dict[str, bool]:
        normalized = {}
        for rank, value in idle.items():
            rank = int(rank)
            if not isinstance(value, bool):
                raise ValueError("idle must be a boolean")
            normalized[str(rank)] = value
        if set(normalized) != set(ranks):
            raise ValueError("forward_ct and idle must name the same ranks")
        return dict(sorted(normalized.items(), key=lambda item: int(item[0])))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._last_progress_at = self._monotonic()
        self._thread = threading.Thread(
            target=self._run,
            name="nexusprof-forward-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def pause(self) -> None:
        with self._pause_lock:
            self._pause_count += 1

    def resume(self) -> None:
        with self._pause_lock:
            self._pause_count = max(0, self._pause_count - 1)
            if self._pause_count:
                return
            self._last_counts = None
            self._last_idle = None
            self._last_progress_at = self._monotonic()

    def _is_paused(self) -> bool:
        with self._pause_lock:
            return self._pause_count > 0

    def _run(self) -> None:
        while not self._stop.wait(self._poll_seconds):
            if self._is_paused():
                continue
            self.probe(now=self._monotonic())

    def observe(self, counts, idle, *, now: float) -> bool:
        counts = self._counts(counts)
        idle = self._idle(idle, counts)
        was_idle = self._last_idle is None or all(self._last_idle.values())
        self._last_idle = idle
        if all(idle.values()):
            self._last_counts = counts
            self._last_progress_at = now
            return False
        if counts != self._last_counts or was_idle:
            self._last_counts = counts
            self._last_progress_at = now
            return False
        if now - self._last_progress_at < self._timeout_seconds:
            return False
        return self._fire(
            "no_forward_progress",
            last=counts,
        )

    def probe(self, *, now: float) -> bool:
        if self._is_paused():
            return False
        if self._busy():
            # Another worker's route holds the engine for a reload, which
            # bounds its own calls; count this worker's deadline from when
            # it lets go, as the serving worker's resume() does.
            self._last_counts = None
            self._last_idle = None
            self._last_progress_at = now
            return False
        try:
            counts, idle = self._sample()
        except Exception as error:
            if self._is_paused():
                return False
            last = self._last_counts or self._expected_counts
            if (
                self._last_progress_at is not None
                and now - self._last_progress_at < self._timeout_seconds
            ):
                return False
            return self._fire(
                "progress_probe_timeout",
                last=last,
                evidence=repr(error),
            )
        if self._is_paused():
            return False
        return self.observe(counts, idle, now=now)

    def _fire(
        self,
        reason: str,
        *,
        last: dict[str, int | None],
        evidence: str | None = None,
    ) -> bool:
        if self._fired:
            return True
        if self._is_paused():
            return False
        self._fired = True
        record = {
            "schema_version": FORWARD_WATCHDOG_SCHEMA,
            "status": "fired",
            "reason": reason,
            "timeout_seconds": self._timeout_seconds,
            "last_forward_ct": last,
            "last_idle": self._last_idle,
            "events": [
                {
                    "rank": int(rank),
                    "crash_class": reason,
                    "forward_ct": count,
                }
                for rank, count in last.items()
            ],
        }
        if evidence is not None:
            record["evidence"] = evidence
        self._stop.set()
        try:
            self._record(record)
        finally:
            self._stop_engine()
        return True


def _watchdog_seconds() -> float:
    raw = os.environ.get(WATCHDOG_SECONDS_ENV)
    if raw is None:
        return DEFAULT_WATCHDOG_SECONDS
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(
            f"{WATCHDOG_SECONDS_ENV} must be a positive finite number"
        ) from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{WATCHDOG_SECONDS_ENV} must be a positive finite number")
    return value
