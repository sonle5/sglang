"""The step plugin's collector and entry point, on CPU without SGLang.

Copied from sonle5/nexus-compiler 4f9111b ``tests/test_measurement.py``. The
test that scores a collector's sidecars stays there, with the reader.
"""

from types import SimpleNamespace

import pytest

from compiler_adapter import step_plugin


class _Mode(SimpleNamespace):
    pass


def _batch(mode, *, reqs, extend=(), prefix=(), forward_iter=None):
    return SimpleNamespace(
        forward_mode=_Mode(name=mode), reqs=[SimpleNamespace(rid=f"r{i}")
                                             for i in range(reqs)],
        extend_lens=list(extend), prefix_lens=list(prefix),
        decoding_reqs=None, forward_iter=forward_iter,
        spec_algorithm=SimpleNamespace(is_none=lambda: False))


def test_the_collector_keeps_the_batch_error(tmp_path):
    collector = step_plugin._Collector(tmp_path, rank_provider=lambda: {})

    def boom(*_):
        raise RuntimeError("illegal memory access")

    with pytest.raises(RuntimeError, match="illegal memory"):
        collector.around_run_batch(boom, SimpleNamespace(),
                                   _batch("DECODE", reqs=1))
    (step,) = step_plugin.read_membership(tmp_path)["steps"]
    assert step["status"] == "exception"


def test_install_without_a_directory_does_nothing(monkeypatch):
    monkeypatch.delenv(step_plugin.OUTPUT_DIR_ENV, raising=False)
    step_plugin.install()  # sglang is not importable here
