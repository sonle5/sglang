"""The step plugin's collector and entry point, on CPU without SGLang.

Copied from sonle5/nexus-compiler 4f9111b ``tests/test_measurement.py``. The
test that scores a collector's sidecars stays there, with the reader.
"""

import os
import time
import warnings
from types import SimpleNamespace

import pytest

from compiler_adapter import step_plugin


class _Mode(SimpleNamespace):
    pass


def _batch(mode, *, reqs, extend=(), prefix=(), forward_iter=None):
    return SimpleNamespace(
        forward_mode=_Mode(name=mode),
        reqs=[SimpleNamespace(rid=f"r{i}") for i in range(reqs)],
        extend_lens=list(extend),
        prefix_lens=list(prefix),
        decoding_reqs=None,
        forward_iter=forward_iter,
        spec_algorithm=SimpleNamespace(is_none=lambda: False),
    )


def test_the_collector_keeps_the_batch_error(tmp_path):
    collector = step_plugin._Collector(tmp_path, rank_provider=lambda: {})

    def boom(*_):
        raise RuntimeError("illegal memory access")

    with pytest.raises(RuntimeError, match="illegal memory"):
        collector.around_run_batch(boom, SimpleNamespace(), _batch("DECODE", reqs=1))
    (step,) = step_plugin.read_membership(tmp_path)["steps"]
    assert step["status"] == "exception"


def test_a_step_records_the_requests_waiting_in_its_scheduler_s_queue(tmp_path):
    """sonle5/nexus-compiler#815: a step's rows record how many requests
    waited in its scheduler's queue as it started, before the batch runs;
    a scheduler with no queue to read records none, and no token error."""
    collector = step_plugin._Collector(tmp_path, rank_provider=lambda: {})
    scheduler = SimpleNamespace(waiting_queue=["a", "b", "c"])
    collector.around_run_batch(
        lambda *_: scheduler.waiting_queue.clear(),
        scheduler,
        _batch("EXTEND", reqs=1, extend=[5], prefix=[2]),
    )
    collector.around_run_batch(
        lambda *_: None, SimpleNamespace(), _batch("DECODE", reqs=1)
    )
    first, second = step_plugin.read_membership(tmp_path)["steps"]
    assert (first["queued_requests"], second["queued_requests"]) == (3, None)
    assert first["valid"] and second["valid"]
    assert first["token_evidence_error"] == second["token_evidence_error"]


def test_install_without_a_directory_does_nothing(monkeypatch):
    monkeypatch.delenv(step_plugin.OUTPUT_DIR_ENV, raising=False)
    step_plugin.install()  # sglang is not importable here


def _step(run_batch, reqs):
    run_batch(lambda *_: None, SimpleNamespace(), _batch("DECODE", reqs=reqs))


def _sidecars(directory, pattern="sglang-*.jsonl"):
    return sorted(directory.glob(pattern))


def _rows(directory, pattern="sglang-*.jsonl"):
    return [
        line
        for path in _sidecars(directory, pattern)
        for line in path.read_text().splitlines()
    ]


def _rows_within(directory, count, pattern="sglang-*.jsonl", seconds=10.0):
    """Wait for ``count`` rows in the sidecars ``pattern`` names."""
    deadline = time.monotonic() + seconds
    while len(_rows(directory, pattern)) < count:
        if time.monotonic() > deadline:
            raise AssertionError(f"{directory}: fewer than {count} rows in {seconds} s")
        time.sleep(0.01)
    return _rows(directory, pattern)


def test_with_a_flush_interval_a_step_only_queues_its_rows(tmp_path):
    """sonle5/sglang#37: no file I/O inside the bracket; the queued rows
    are written by the flush the thread (or the exit) runs."""
    collector = step_plugin._Collector(
        tmp_path, rank_provider=lambda: {}, flush_seconds=3600
    )
    _step(collector.around_run_batch, reqs=2)
    assert _sidecars(tmp_path) == []
    collector._flush()
    (step,) = step_plugin.read_membership(tmp_path)["steps"]
    assert step["valid"] and step["decode_rows"] == 2


def _install(tmp_path, monkeypatch, flush=None):
    """install() as SGLang's plugin loader runs it; returns its step hook."""
    registered = {}
    registry = SimpleNamespace(
        register=lambda target, hook, kind: registered.setdefault(target, hook)
    )
    monkeypatch.setattr(
        step_plugin.compat,
        "hooks",
        lambda: (registry, SimpleNamespace(AROUND="around", AFTER="after")),
    )
    monkeypatch.setattr(step_plugin, "_installed", False)
    monkeypatch.setenv(step_plugin.OUTPUT_DIR_ENV, str(tmp_path))
    if flush is None:
        monkeypatch.delenv(step_plugin.FLUSH_ENV, raising=False)
    else:
        monkeypatch.setenv(step_plugin.FLUSH_ENV, flush)
    step_plugin.install()
    return registered[step_plugin._STEP_TARGET]


def test_the_flush_env_has_a_thread_write_the_rows(tmp_path, monkeypatch):
    _step(_install(tmp_path, monkeypatch, flush="0.05"), reqs=3)
    assert len(_rows_within(tmp_path, 2)) == 2
    (step,) = step_plugin.read_membership(tmp_path)["steps"]
    assert step["valid"] and step["decode_rows"] == 3


def test_without_the_flush_env_each_row_is_written_as_it_comes(tmp_path, monkeypatch):
    _step(_install(tmp_path, monkeypatch), reqs=1)
    (path,) = _sidecars(tmp_path)
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize("flush", ["0", "-1", "nan", "inf", "soon"])
def test_a_flush_interval_that_is_not_a_positive_time_fails_install(
    tmp_path, monkeypatch, flush
):
    with pytest.raises(ValueError):
        _install(tmp_path, monkeypatch, flush=flush)
    assert step_plugin._installed is False


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_process_writes_its_own_rows_from_its_own_thread(tmp_path):
    collector = step_plugin._Collector(
        tmp_path, rank_provider=lambda: {}, flush_seconds=0.2
    )
    _step(collector.around_run_batch, reqs=1)  # queued; the flusher sleeps
    with warnings.catch_warnings():
        # The parent's flusher thread is running: the case under test.
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        status = 1
        try:
            # Only the child's own thread can write its rows: it never
            # flushes by hand.
            _step(collector.around_run_batch, reqs=2)
            _rows_within(tmp_path, 2, f"sglang-p{os.getpid()}-*.jsonl")
            status = 0
        finally:
            os._exit(status)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    collector._flush()  # the parent's rows, whether or not its thread woke
    steps = step_plugin.read_membership(tmp_path)["steps"]
    assert sorted(
        (step["pid"], step["decode_rows"], step["valid"]) for step in steps
    ) == sorted([(os.getpid(), 1, True), (child, 2, True)])
    # The child dropped the rows the parent had queued: no file holds a
    # row twice.
    assert len(_rows(tmp_path)) == 4 and len(_sidecars(tmp_path)) == 2
