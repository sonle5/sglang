"""Per-step token and time records that separate prefill from decode.

Paper l.416-418: "We decouple prefill from decode measurements". SGLang
loads :func:`install` as a ``sglang.srt.plugins`` entry point (named in
``engines/sglang.json`` plugins) in every process; it opts in only when
``NEXUS_COMPILER_SGLANG_STEP_DIR`` names a directory. Each scheduler process
appends one JSONL file of ``step_start``/``step_end`` rows bracketing
``Scheduler.run_batch`` (host wall time, not device time; App. C.3
l.2731-2736: time at pass boundaries), with the batch's fresh prefill
tokens and decode rows and the requests waiting in its scheduler's queue as
it starts, plus a ``step_result`` row carrying a speculative step's accepted
tokens. Ported from nexusprof sglang_step_plugin.py
(``_Collector``, ``install``, ``read_membership``), without ROCTx scope
markers, request bridges and device-memory rows. The row schema is
``compiler.sglang_membership.v4``: v3's rows under the compiler's name.

With ``NEXUS_COMPILER_SGLANG_STEP_FLUSH_SECONDS`` set, the step path only
queues its rows. A daemon thread in each process writes them, flushing and
fsyncing every that many seconds and at exit, so no file I/O falls inside
the bracket (sonle5/sglang#37). Without it each row is written as it comes.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path

from . import compat

SCHEMA_VERSION = "compiler.sglang_membership.v4"
OUTPUT_DIR_ENV = "NEXUS_COMPILER_SGLANG_STEP_DIR"
FLUSH_ENV = "NEXUS_COMPILER_SGLANG_STEP_FLUSH_SECONDS"
MAX_PENDING_STEPS = 1024
_STEP_TARGET = "sglang.srt.managers.scheduler.Scheduler.run_batch"
_RESULT_TARGET = "sglang.srt.managers.scheduler.Scheduler.process_batch_result"
_RANK_FIELDS = (
    "rank",
    "tp_rank",
    "pp_rank",
    "dp_rank",
    "gpu_id",
    "dp_world_size",
    "tp_world_size",
    "pp_world_size",
    "attn_dp_rank",
    "attn_dp_size",
)
_TOKEN_FIELDS = (
    "worker_role",
    "forward_iter",
    "batch_size",
    "fresh_prefill_tokens",
    "cached_prefill_tokens",
    "decode_rows",
    "speculative_decoding",
    "queued_requests",
)
_RESULT_FIELDS = (
    "accepted_tokens",
    "correct_drafts",
    "correct_drafts_per_req",
    "draft_ms",
    "verify_ms",
)
_installed = False


def _count(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _error_text(error: BaseException) -> str:
    return f"{type(error).__qualname__}: {error}"


def _rank_fields() -> dict:
    """SGLang's published placement of this scheduler process."""
    fields = dict.fromkeys(_RANK_FIELDS)
    try:
        get_device, get_parallel = compat.device_context()

        parallel = get_parallel()
        for name, attribute in (
            ("rank", "launch_world_rank"),
            ("tp_rank", "tp_rank"),
            ("pp_rank", "pp_rank"),
            ("dp_rank", "dp_rank"),
            ("dp_world_size", "dp_size"),
            ("tp_world_size", "tp_size"),
            ("pp_world_size", "pp_size"),
            ("attn_dp_rank", "attn_dp_rank"),
            ("attn_dp_size", "attn_dp_size"),
        ):
            fields[name] = getattr(parallel, attribute, None)
        fields["gpu_id"] = get_device().gpu_id
    except Exception:  # placement is evidence, never a scheduler failure
        pass
    return fields


def _token_fields(batch, scheduler) -> tuple[dict, str | None]:
    """Fresh prefill tokens and decode rows of one batch before it runs.

    An EXTEND or MIXED batch carries its decode rows (``decoding_reqs``)
    after the prompt rows, so neither count is read from the mode alone.
    """
    errors = []
    fresh = cached = decode = batch_size = None
    try:
        mode = batch.forward_mode.name.upper()
        batch_size = len(batch.reqs)
        tail = len(getattr(batch, "decoding_reqs", None) or ())
        if mode in {"DECODE", "TARGET_VERIFY"}:
            fresh, cached, decode = 0, 0, batch_size
        elif mode in {"EXTEND", "MIXED"}:
            rows = batch_size - tail
            fresh = sum(list(batch.extend_lens)[:rows])
            cached = sum(list(batch.prefix_lens)[:rows])
            decode = tail
        elif mode == "IDLE":
            fresh, cached, decode = 0, 0, 0
        else:
            errors.append(f"mode {mode!r} has no token accounting rule")
    except Exception as error:
        errors.append(_error_text(error))
    speculative = None
    for owner in (batch, scheduler):
        try:
            speculative = not owner.spec_algorithm.is_none()
            break
        except Exception:  # the other owner may carry it
            continue
    try:
        role = scheduler.disaggregation_mode
        role = str(getattr(role, "value", role)).lower()
    except Exception:  # an undisaggregated tree has no role
        role = None
    return {
        "worker_role": role,
        "forward_iter": _count(getattr(batch, "forward_iter", None)),
        "batch_size": batch_size,
        "fresh_prefill_tokens": fresh,
        "cached_prefill_tokens": cached,
        "decode_rows": decode,
        "speculative_decoding": speculative,
    }, "; ".join(errors) or None


def _queued(scheduler) -> int | None:
    """The requests waiting in the scheduler's queue as a step starts, the
    count SGLang's log names ``#queue-req`` (sonle5/nexus-compiler#815); None
    when it has none to read."""
    try:
        return len(scheduler.waiting_queue)
    except Exception:  # evidence, never a scheduler failure
        return None


def _result_fields(result, decode_rows, speculative) -> tuple[dict, str | None]:
    """Accepted tokens of one processed batch: decode rows plus correct
    drafts under speculative decoding, the decode rows otherwise."""
    if speculative is not True:
        return {
            "accepted_tokens": decode_rows,
            "correct_drafts": 0,
            "correct_drafts_per_req": None,
            "draft_ms": None,
            "verify_ms": None,
        }, None
    try:
        drafts = 0 if decode_rows == 0 else _count(result.num_correct_drafts)
        per_request = getattr(result, "num_correct_drafts_per_req_cpu", None)
        per_request = None if per_request is None else list(per_request)
        if drafts is None or decode_rows is None:
            raise ValueError("num_correct_drafts is not a count")
        return {
            "accepted_tokens": decode_rows + drafts,
            "correct_drafts": drafts,
            "correct_drafts_per_req": per_request,
            "draft_ms": getattr(result, "draft_ms", None),
            "verify_ms": getattr(result, "verify_ms", None),
        }, None
    except Exception as error:
        return dict.fromkeys(_RESULT_FIELDS), _error_text(error)


class _Collector:
    """Append one scheduler process's step rows to one JSONL file."""

    def __init__(self, output_dir, *, rank_provider=_rank_fields, flush_seconds=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._rank_provider = rank_provider
        self._pid = None
        self._pending: dict[int, dict] = {}
        self._evictions = 0
        self._flush_seconds = flush_seconds
        self._queued: list[tuple[Path, str]] = []
        self._files: dict[Path, int] = {}
        self._write_lock = threading.Lock()
        if flush_seconds is not None:
            atexit.register(self._flush)

    def _next(self) -> tuple[int, str, int]:
        with self._lock:
            if os.getpid() != self._pid:  # a fork is a new identity
                self._pid, self._nonce = os.getpid(), uuid.uuid4().hex
                self._sequence, self._evictions = 0, 0
                self._pending.clear()
                if self._flush_seconds is not None:
                    # The parent writes the rows it queued, and its flusher
                    # thread did not survive the fork: this process starts
                    # its own, with its own files and write lock.
                    self._queued.clear()
                    self._files, self._write_lock = {}, threading.Lock()
                    threading.Thread(
                        target=self._flush_every,
                        name="compiler-step-flush",
                        daemon=True,
                    ).start()
            sequence = self._sequence
            self._sequence += 1
            return self._pid, self._nonce, sequence

    def _append(self, row: dict) -> None:
        path = self.output_dir / f"sglang-p{row['pid']}-{row['process_nonce']}.jsonl"
        line = json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n"
        if self._flush_seconds is not None:
            with self._lock:
                self._queued.append((path, line))
            return
        with self._lock, path.open("a", encoding="utf-8") as stream:
            stream.write(line)

    def _flush_every(self) -> None:
        while True:
            time.sleep(self._flush_seconds)
            self._flush()

    def _flush(self) -> None:
        """Append the queued rows, each file opened once, then fsync it."""
        if self._pid != os.getpid():  # this process queued no row
            return
        with self._write_lock:
            with self._lock:
                queued, self._queued = self._queued, []
            lines: dict[Path, list[str]] = {}
            for path, line in queued:
                lines.setdefault(path, []).append(line)
            for path, rows in lines.items():
                try:
                    if path not in self._files:
                        self._files[path] = os.open(
                            path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666
                        )
                    data = memoryview("".join(rows).encode("utf-8"))
                    while data:
                        data = data[os.write(self._files[path], data) :]
                    os.fsync(self._files[path])
                except Exception:  # a failed write drops its rows, as before
                    pass

    def _row(self, event: str, pid, nonce, sequence, **fields) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "event": event,
            "pid": pid,
            "process_nonce": nonce,
            "sequence": sequence,
            "native_thread_id": threading.get_native_id(),
            "epoch_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            **fields,
        }

    def around_run_batch(self, original, *args, **kwargs):
        """Bracket one ``run_batch`` call; its result or error is kept."""
        scheduler = args[0] if args else kwargs.get("self")
        batch = args[1] if len(args) > 1 else kwargs.get("batch")
        metadata_error = None
        try:
            rids = [request.rid for request in batch.reqs]
            mode = batch.forward_mode.name
            ranks = self._rank_provider()
        except Exception as error:
            rids, mode, ranks = [], "<unavailable>", dict.fromkeys(_RANK_FIELDS)
            metadata_error = _error_text(error)
        tokens, token_error = _token_fields(batch, scheduler)
        pid, nonce, sequence = self._next()
        marker = f"compiler:sglang-step:r{ranks.get('rank')}-p{pid}-{nonce}:{sequence}"
        common = {
            **ranks,
            **tokens,
            "queued_requests": _queued(scheduler),
            "marker": marker,
            "rids": rids,
            "mode": mode,
            "metadata_error": metadata_error,
            "pending_step_evictions": self._evictions,
        }
        try:
            self._append(
                self._row(
                    "step_start",
                    pid,
                    nonce,
                    sequence,
                    **common,
                    token_evidence_error=token_error,
                )
            )
        except Exception:  # evidence is subordinate to the scheduler
            pass
        status, failure, result = "ok", None, None
        try:
            result = original(*args, **kwargs)
        except BaseException as error:
            status, failure = "exception", _error_text(error)
            raise
        finally:
            speculative = tokens["speculative_decoding"]
            fields, error = (
                (
                    dict.fromkeys(_RESULT_FIELDS),
                    "accepted-token evidence pending process_batch_result",
                )
                if speculative
                else _result_fields(result, tokens["decode_rows"], speculative)
            )
            try:
                self._append(
                    self._row(
                        "step_end",
                        pid,
                        nonce,
                        sequence,
                        **common,
                        **fields,
                        status=status,
                        error=failure,
                        token_evidence_error=token_error or error,
                    )
                )
            except Exception:  # never replace the batch's own outcome
                pass
            # run_batch assigns forward_iter, so it is read after the call.
            forward_iter = _count(getattr(batch, "forward_iter", None))
            if speculative and status == "ok" and forward_iter is not None:
                with self._lock:
                    while len(self._pending) >= MAX_PENDING_STEPS:
                        self._pending.pop(next(iter(self._pending)))
                        self._evictions += 1
                    self._pending[forward_iter] = {
                        "ranks": ranks,
                        "marker": marker,
                        "sequence": sequence,
                        "decode_rows": tokens["decode_rows"],
                    }
        return result

    def record_step_result(self, batch, result) -> None:
        """Attach a speculative step's accepted tokens once SGLang has
        resolved its result."""
        try:
            with self._lock:
                pending = self._pending.pop(
                    _count(getattr(batch, "forward_iter", None)), None
                )
            if pending is None:
                return
            fields, error = _result_fields(result, pending["decode_rows"], True)
            pid, nonce, sequence = self._next()
            self._append(
                self._row(
                    "step_result",
                    pid,
                    nonce,
                    sequence,
                    **pending["ranks"],
                    marker=pending["marker"],
                    step_sequence=pending["sequence"],
                    forward_iter=batch.forward_iter,
                    **fields,
                    token_evidence_error=error,
                )
            )
        except Exception:  # evidence is subordinate to the scheduler
            return


def install() -> None:
    """``sglang.srt.plugins`` entry point; opt in with an output directory."""
    global _installed
    destination = os.environ.get(OUTPUT_DIR_ENV)
    if _installed or not destination:
        return
    flush = os.environ.get(FLUSH_ENV)
    flush_seconds = float(flush) if flush else None
    if flush_seconds is not None and not (
        math.isfinite(flush_seconds) and flush_seconds > 0
    ):
        raise ValueError(f"{FLUSH_ENV}={flush!r} is not a positive number of seconds")
    HookRegistry, HookType = compat.hooks()

    collector = _Collector(destination, flush_seconds=flush_seconds)
    HookRegistry.register(
        _STEP_TARGET,
        lambda original, *a, **k: collector.around_run_batch(original, *a, **k),
        HookType.AROUND,
    )
    # The registry passes the wrapped call's return (None) first.
    HookRegistry.register(
        _RESULT_TARGET,
        lambda _returned, *a, **k: collector.record_step_result(
            a[1] if len(a) > 1 else k.get("batch"),
            a[2] if len(a) > 2 else k.get("result"),
        ),
        HookType.AFTER,
    )
    _installed = True


def sidecar_sizes(output_dir) -> dict[str, int]:
    """Each sidecar's byte size now: the offsets a later read starts at."""
    return {
        path.name: path.stat().st_size
        for path in Path(output_dir).glob("sglang-*.jsonl")
    }


def _rows(output_dir, offsets) -> list[dict]:
    paths = sorted(Path(output_dir).glob("sglang-*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"{output_dir}: no SGLang step sidecars")
    rows = []
    for path in paths:
        with path.open("rb") as stream:
            stream.seek((offsets or {}).get(path.name, 0))
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # the engine is still appending this row
                row = json.loads(line)
                if row.get("event") in {"step_start", "step_end", "step_result"}:
                    rows.append(row)
    return rows


def read_membership(output_dir, *, offsets=None, window=None) -> dict:
    """Pair each step's start, end and result rows into one step record.

    ``offsets`` (from :func:`sidecar_sizes`) skips rows written before a
    window opened; ``window`` is ``(start_ns, end_ns)`` realtime and keeps
    steps whose bracket lies inside it. A step is ``valid`` when it has
    one start, one end with the same marker and mode, at most one result
    and no metadata error; a speculative step's accepted tokens come from
    its result row.
    """
    starts, ends, results = {}, {}, {}
    duplicated = set()
    for row in _rows(output_dir, offsets):
        key = (
            row["pid"],
            row["process_nonce"],
            row.get("step_sequence", row["sequence"]),
        )
        table = {"step_start": starts, "step_end": ends, "step_result": results}[
            row["event"]
        ]
        if key in table:
            duplicated.add(key)
        table[key] = row
    evictions = {}
    steps = []
    for key, start in starts.items():
        end = ends.get(key)
        result = results.get(key)
        identity = key[:2]
        evictions[identity] = max(
            evictions.get(identity, 0), start.get("pending_step_evictions", 0)
        )
        if window is not None and (
            end is None or start["epoch_ns"] < window[0] or end["epoch_ns"] > window[1]
        ):
            continue
        valid = (
            end is not None
            and key not in duplicated
            and not start.get("metadata_error")
            and end["marker"] == start["marker"]
            and end["mode"] == start["mode"]
        )
        source = result if result is not None else end or {}
        steps.append(
            {
                "schema_version": start["schema_version"],
                "pid": start["pid"],
                "process_nonce": start["process_nonce"],
                "sequence": start["sequence"],
                "marker": start["marker"],
                "mode": start["mode"],
                **{name: start.get(name) for name in (*_RANK_FIELDS, *_TOKEN_FIELDS)},
                **{name: source.get(name) for name in _RESULT_FIELDS},
                "token_evidence_error": source.get("token_evidence_error"),
                "valid": valid,
                "status": end["status"] if end else "incomplete",
                "start_epoch_ns": start["epoch_ns"],
                "start_monotonic_ns": start["monotonic_ns"],
                "end_epoch_ns": end["epoch_ns"] if end else None,
                "elapsed_epoch_ns": (
                    end["epoch_ns"] - start["epoch_ns"] if end else None
                ),
            }
        )
        if result is not None and _count(result.get("forward_iter")) is not None:
            # run_batch assigns the iteration only after the start row.
            steps[-1]["forward_iter"] = result["forward_iter"]
    return {"steps": steps, "pending_step_evictions": sum(evictions.values())}
