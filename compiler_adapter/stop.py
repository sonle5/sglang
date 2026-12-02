"""Stopping the engine and confirming the stop."""

from __future__ import annotations

import os
import signal
import time

#: How long a stop is given to take effect before it is escalated. A
#: SIGQUIT the engine honours lands in well under a second; this is a
#: bound on a signal that was swallowed, not a wait for a healthy exit.
DEFAULT_STOP_DEADLINE_S = 20.0


def _pid_alive(pid: int) -> bool:
    """Whether ``pid`` is still running.

    ``os.kill(pid, 0)`` asks only whether the pid exists, so it answers
    True for a process that is tearing down but has not exited yet.
    That is the right question here: the escalation exists for a
    process still alive because its signal was swallowed.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop_confirmed(
    stop_engine,
    *,
    pid: int | None,
    deadline_seconds: float,
    alive=None,
    escalate=None,
    kill=None,
) -> dict:
    """Stop the engine and prove it stopped, escalating if it did not.

    ``stop_engine`` sends SIGQUIT, which SGLang's main process turns
    into an orderly teardown. A profiler that wraps the server as pid 1
    intercepts that signal first: on the K3 tier-0 slice rocprofv3
    logged "will wait for 3 children to exit" and the children never
    did, so the engine neither died nor answered and the caller spent
    its entire 600 s reply timeout waiting on a process that was never
    going to reply.

    ``pid`` is the process ``stop_engine`` signals. Escalation needs it,
    and only the caller that built the stop knows which process that
    is, so a caller that cannot name one gets no escalation: the stop
    is recorded unverifiable rather than SIGKILLing a pid this function
    guessed at. SIGKILL cannot be caught, so the handler that swallowed
    the first signal does not get to hold this one. Only that process
    is killed, never its group, which a serving boot shares with the
    run that launched it.

    The escalation is polled too. A signal sent is not an exit: SIGKILL
    is uncatchable but not instant, and a process wedged in an
    uninterruptible kernel wait survives it. ``confirmed`` therefore
    answers whether the process is gone rather than whether a signal
    was delivered, so a caller can tell an engine that died from one
    still holding the device.
    """
    record = {"signalled": True, "confirmed": False, "escalated": False}
    try:
        stop_engine()
    except BaseException as error:
        record["error"] = repr(error)
        return record
    if alive is None:
        if pid is None:
            record["confirmed"] = None
            record["reason"] = "no stop target pid; stop is unverifiable"
            return record
        alive = lambda: _pid_alive(pid)
    if escalate is None:
        if pid is None:
            escalate = lambda: None
        else:
            send = os.kill if kill is None else kill
            escalate = lambda: send(pid, signal.SIGKILL)
    interval = min(0.1, max(0.01, deadline_seconds / 20))
    deadline = time.monotonic() + max(0.0, deadline_seconds)
    while True:
        if not alive():
            record["confirmed"] = True
            return record
        if time.monotonic() >= deadline:
            break
        time.sleep(interval)
    try:
        escalate()
        record["escalated"] = True
    except BaseException as error:
        record["escalation_error"] = repr(error)
        return record
    deadline = time.monotonic() + max(0.0, deadline_seconds)
    while True:
        if not alive():
            record["confirmed"] = True
            return record
        if time.monotonic() >= deadline:
            record["reason"] = (
                f"pid {pid} outlived SIGKILL by {deadline_seconds:g} s; "
                "it still holds whatever the engine held"
            )
            return record
        time.sleep(interval)
