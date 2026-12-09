from __future__ import annotations

import time
from collections import deque
from typing import Deque, List, Optional, Tuple

from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
)

# Pause windows kept for prefill busy accounting.
PAUSE_WINDOWS_MAX = 1024


class PauseState:
    """The state of the engine's pause: whether it is paused (`pause_generation`
    until `continue_generation`), the inputs held behind a pause until the loop
    reaches a point where it can apply it, and the pause windows that step timing
    leaves out. The event loops ask it whether they may launch."""

    def __init__(self) -> None:
        self._paused = False
        # Received inputs not yet dispatched, in order: a held pause and all after it.
        self._held_inputs: List = []
        # Whether a held pause also waits for an attention-DP vote; set by take_inputs.
        self._needs_vote = False
        # Every DP rank holds a pause; the one held here goes once nothing stops it.
        self._pause_agreed = False
        # Closed pause windows a later prefill step may still overlap; not busy time.
        self._windows: Deque[Tuple[float, float]] = deque(maxlen=PAUSE_WINDOWS_MAX)
        self._window_start: Optional[float] = None

    @property
    def paused(self) -> bool:
        return self._paused

    def holds_inputs(self) -> bool:
        return bool(self._held_inputs)

    def may_launch(self) -> bool:
        """No new batch while paused or while a pause is held, unless the held
        pause still waits for its vote, which only a new batch's gather carries."""
        if self._paused:
            return False
        return not self._held_inputs or (self._needs_vote and not self._pause_agreed)

    def release_held_pause(self) -> None:
        """Agree on the pause held now: it goes on the first `take_inputs` that no
        longer stops at it. With none held there is nothing to agree on: a later
        pause waits for its own vote."""
        if self._held_inputs:
            self._pause_agreed = True

    def take_inputs(
        self, received: List, *, stop_at_pause: bool, needs_vote: bool
    ) -> List:
        """Queue `received` after the held inputs and return the ones to dispatch
        now: those before the first pause that finds the engine running and must
        wait, which stays held with everything after it. It waits while the caller
        passes `stop_at_pause`, and with `needs_vote` until `release_held_pause`.
        A pause that finds the engine paused has no step to wait for, so it goes."""
        self._held_inputs.extend(received)
        self._needs_vote = needs_vote
        agreed = self._pause_agreed
        num_to_dispatch = len(self._held_inputs)
        if stop_at_pause or needs_vote:
            paused = self._paused
            for index, req in enumerate(self._held_inputs):
                if isinstance(req, ContinueGenerationReqInput):
                    paused = False
                elif isinstance(req, PauseGenerationReqInput) and not paused:
                    if stop_at_pause or (needs_vote and not agreed):
                        num_to_dispatch = index
                        break
                    # The agreement is spent: a later pause waits for its own vote.
                    agreed = False
                    paused = True
        to_dispatch = self._held_inputs[:num_to_dispatch]
        del self._held_inputs[:num_to_dispatch]
        # An agreement outlives a take only while its pause is still held.
        self._pause_agreed = agreed and bool(self._held_inputs)
        return to_dispatch

    def pause(self) -> None:
        self._paused = True

    def start_window(self) -> None:
        """Start the pause window, unless one is open: an in-place pause starts it
        at once, a retract once the in-flight result has drained."""
        if self._window_start is None:
            self._window_start = time.monotonic()

    def resume(self) -> None:
        self._paused = False
        if self._window_start is not None:
            self._windows.append((self._window_start, time.monotonic()))
            self._window_start = None

    def consume_paused_time(self, start_ts: float, end_ts: float) -> float:
        """Seconds of [start_ts, end_ts] spent paused, the open window included.
        Drops the closed windows that end by `end_ts`: later prefill steps start at
        or after it."""
        windows = list(self._windows)
        if self._window_start is not None:
            # A result processed while still paused excludes the pause so far.
            windows.append((self._window_start, end_ts))
        paused = sum(max(0.0, min(end_ts, b) - max(start_ts, a)) for a, b in windows)
        while self._windows and self._windows[0][1] <= end_ts:
            self._windows.popleft()
        return paused
