"""The forward swap, restore and recapture on every rank (l.356-357, Fig. 3).

Fakes stand in for SGLang's scheduler and graph modules the way nexusprof's
own suite does (tests/test_sglang_engine_control.py there). The candidate is
the retained DSv4.1 identity forward (dsv41_r40), and the DSpark DP2 records
are the alpha A2 run's own rank files.
"""

import asyncio
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from compiler_adapter import (
    constants,
    errors,
)
from compiler_adapter import forward as forward_module
from compiler_adapter import (
    graphs,
)
from compiler_adapter import hot_reload as hot_reload_module
from compiler_adapter import (
    kv_pool,
    plugin,
    progress,
    records,
    relay,
    text_replay,
)
from compiler_adapter import request as request_module
from compiler_adapter import topology as topology_module

FIXTURES = Path(__file__).parent / "fixtures"
A2 = FIXTURES / "engine_control" / "a2_pr2128_alpha_20261110T033303Z"


@pytest.fixture(autouse=True)
def sglang_graph_modules(monkeypatch):
    """SGLang's graph setup and draft contexts, reduced to what is called."""
    calls = []

    def module(name, **attributes):
        value = ModuleType(name)
        value.__path__ = []
        value.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, value)
        return value

    for parent in (
        "sglang",
        "sglang.srt",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.model_runner_components",
        "sglang.srt.model_executor.runner_utils",
        "sglang.srt.speculative",
    ):
        if parent not in sys.modules:
            module(parent)

    def drop(*, decode_runner, eager_runner):
        if decode_runner is not None and decode_runner is not eager_runner:
            decode_runner.backend.cleanup()

    module(
        "sglang.srt.model_executor.model_runner_components.cuda_graph_setup",
        drop_elastic_cuda_graph_state=drop,
        refresh_deep_gemm_layout_memory_budget=(
            lambda runner: runner.calls.append("refresh_budget")
        ),
    )
    module(
        "sglang.srt.model_executor.runner_utils.pool",
        get_global_graph_memory_pool=lambda: None,
        set_global_graph_memory_pool=lambda value: None,
    )

    class Context:
        def __enter__(self):
            calls.append("enter_pp")

        def __exit__(self, *args):
            calls.append("exit_pp")

    module("sglang.srt.speculative.spec_utils", draft_pp_context=Context)
    # The flags process_state reads. torch keeps them in C, out of reach of
    # the boot state, as this closure keeps ``precision``.
    precision = {"value": "highest"}
    module(
        "torch",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(
                matmul=SimpleNamespace(
                    allow_tf32=False,
                    allow_fp16_reduced_precision_reduction=True,
                    allow_bf16_reduced_precision_reduction=True,
                )
            ),
            cudnn=SimpleNamespace(
                allow_tf32=True, deterministic=False, benchmark=False
            ),
        ),
        cuda=SimpleNamespace(is_available=lambda: False),
        get_default_dtype=lambda: "torch.float32",
        get_float32_matmul_precision=lambda: precision["value"],
        set_float32_matmul_precision=(lambda value: precision.update(value=value)),
        are_deterministic_algorithms_enabled=lambda: False,
        is_grad_enabled=lambda: False,
        is_inference_mode_enabled=lambda: True,
    )
    yield calls


class FakeRunner:
    def __init__(self, calls):
        self.calls = calls
        self._kernel_warmed_up = True
        self.eager_runner = object()
        self.decode_cuda_graph_runner = self._graph()
        self.prefill_cuda_graph_runner = self.eager_runner

    def _graph(self):
        return SimpleNamespace(
            backend=SimpleNamespace(cleanup=lambda: self.calls.append("release_decode"))
        )

    def recapture_decode_cuda_graph(self):
        assert not self._kernel_warmed_up
        self.calls.append("recapture_decode")
        self.decode_cuda_graph_runner = self._graph()


class Model:
    """A served model whose class defines ``forward``."""

    def __init__(self):
        self.calls = []

    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        self.calls.append(input_ids)
        return ("stock", input_ids)


def _scheduler(calls, *, speculative=False):
    """A scheduler; ``speculative`` adds a draft worker whose runner SGLang
    reports through ``weight_update_runners`` (any speculative algorithm)."""
    runner = FakeRunner(calls)
    runner.model = Model()
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=runner, model_runner_list=[runner]),
        spec_algorithm=SimpleNamespace(is_none=lambda: not speculative),
        draft_worker=None,
    )
    if speculative:
        draft = FakeRunner(calls)
        draft.token_to_kv_pool = object()
        scheduler.draft_worker = SimpleNamespace(
            weight_update_runners=lambda: [("draft", draft)]
        )
    return scheduler


def _world(width=1, rank=0, first_rank=0, dp_ranks=1) -> dict:
    """What this fork's SGLang publishes about the WORLD a scheduler
    joined: ``launch_world_size``/``launch_world_rank``, the WORLD group,
    ``num_dp_ranks`` and the groups engine control reads its leader from."""
    group = SimpleNamespace(first_rank=first_rank)
    return {
        "launch_world_size": width,
        "launch_world_rank": rank,
        "num_dp_ranks": dp_ranks,
        "world_group": SimpleNamespace(cpu_group=object()),
        "tp_group": group,
        "attn_tp_group": group,
    }


def _a2_parallel():
    return SimpleNamespace(
        **_world(width=2, dp_ranks=2),
        tp_size=2,
        attn_tp_size=1,
        attn_dp_size=2,
        attn_dp_enabled=True,
        dp_size=1,
        pp_size=1,
        nnodes=1,
        enable_dp_attention_local_control_broadcast=True,
    )


def _stage_identity_forward(root: Path) -> tuple[str, str]:
    relative = "candidates/dsv41_identity_forward.py"
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    source = FIXTURES / "dsv41_r40" / "dsv41_identity_forward.py"
    target.write_bytes(source.read_bytes())
    return relative, hashlib.sha256(target.read_bytes()).hexdigest()


def _lockstep(peers: int):
    """A gather in which ``peers`` other ranks reported what this one did."""

    def gather(value):
        return [value] + [
            dict(value, rank=rank) if isinstance(value, dict) else value
            for rank in range(1, peers + 1)
        ]

    return gather


def _reload(scheduler, root, *, job, gather=None, **request):
    return hot_reload_module.hot_reload(
        scheduler,
        job=job,
        attempt="a1",
        output_dir=root,
        allowed=("sglang.srt.models",),
        rank=0,
        gather=gather or _lockstep(0),
        stop_engine=lambda: None,
        **request,
    )


def test_the_dsv41_identity_forward_swaps_and_restores_the_bound_baseline(tmp_path):
    calls = []
    scheduler = _scheduler(calls)
    model = scheduler.tp_worker.model_runner.model
    forward, digest = _stage_identity_forward(tmp_path)

    record = _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )

    assert record["status"] == "reloaded"
    assert record["forward"] == {"path": forward, "sha256": digest, "installed": True}
    assert "forward" in vars(model)
    assert model.forward(1, 2, 3) == ("stock", 1)
    assert calls.count("recapture_decode") == 1

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert restored["status"] == "reloaded"
    assert restored["forward"]["restored"] is True
    assert "forward" not in vars(model)
    assert not hasattr(model, constants.BASELINE_FORWARD_ATTR)
    assert calls.count("recapture_decode") == 2
    written = json.loads((tmp_path / "restore-A0" / "a1" / "rank-0.json").read_text())
    assert written["status"] == "reloaded"


def test_the_stock_forward_is_the_class_forward_on_every_rank(tmp_path):
    """The null candidate (l.356-357): same code, its own function object."""
    calls = []
    scheduler = _scheduler(calls)
    model = scheduler.tp_worker.model_runner.model

    record = _reload(
        scheduler, tmp_path, job="null-1", stock_forward=True, gather=_lockstep(3)
    )

    assert record["forward"]["sha256"] == forward_module.stock_forward_digest(Model())
    assert record["forward"]["path"].endswith("Model.forward")
    assert model.forward.__func__ is not Model.forward
    assert model.forward.__func__.__code__ is Model.forward.__code__
    assert [status["rank"] for status in record["recapture_group"]] == [0, 1, 2, 3]
    _reload(scheduler, tmp_path, job="restore-null-1", restore=True)
    assert "forward" not in vars(model)


def test_a_rank_that_disagrees_on_the_forward_undoes_every_swap(tmp_path):
    calls = []
    scheduler = _scheduler(calls)
    model = scheduler.tp_worker.model_runner.model
    forward, digest = _stage_identity_forward(tmp_path)

    def gather(value):
        peer = dict(value, rank=1)
        if value.get("stage") == "swap":
            peer["forward_installed"] = False
        return [value, peer]

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
            gather=gather,
        )

    assert "forward" not in vars(model)
    assert "recapture_decode" not in calls


def test_a_forward_whose_digest_differs_is_refused_before_the_swap(tmp_path):
    scheduler = _scheduler([])
    forward, _ = _stage_identity_forward(tmp_path)

    with pytest.raises(RuntimeError, match="prepare failed"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256="0" * 64,
        )

    record = json.loads((tmp_path / "candidate-b1" / "a1" / "rank-0.json").read_text())
    assert "forward source is" in record["ranks_failed"]["0"]


def test_a_failed_recapture_whose_rollback_fails_stops_the_engine(tmp_path):
    """nexus-compiler#722: a decode recapture that fails is rolled back
    once; when capturing the previous forward fails too, the engine stops,
    as every failed recapture did before."""
    calls = []
    scheduler = _scheduler(calls)
    runner = scheduler.tp_worker.model_runner
    runner.recapture_decode_cuda_graph = lambda: (_ for _ in ()).throw(
        RuntimeError("capture broke")
    )
    stopped = []

    with pytest.raises(RuntimeError, match="recapture and its rollback failed"):
        hot_reload_module.hot_reload(
            scheduler,
            job="null-1",
            attempt="a1",
            output_dir=tmp_path,
            allowed=("x",),
            rank=0,
            gather=_lockstep(0),
            stock_forward=True,
            stop_engine=lambda: stopped.append(True),
            stop_pid=None,
        )

    record = json.loads((tmp_path / "null-1" / "a1" / "rank-0.json").read_text())
    assert stopped == [True]
    assert record["status"] == "recapture and its rollback failed; engine stopped"
    assert "capture broke" in record["ranks_failed"]["0"]
    assert record["rollback"]["recaptured"] == []
    assert "forward" not in vars(scheduler.tp_worker.model_runner.model)


GIB = 1 << 30


def _device(monkeypatch, *free_gib):
    """torch.cuda.mem_get_info, reading ``free_gib`` in turn of 192 GiB."""
    readings = iter(free_gib)
    monkeypatch.setattr(
        sys.modules["torch"].cuda,
        "mem_get_info",
        lambda: (int(next(readings) * GIB), 192 * GIB),
        raising=False,
    )


def test_each_recapture_records_free_device_memory_around_it(tmp_path, monkeypatch):
    """nexus-compiler#722: a swap's and a restore's rank records carry free
    and total device memory before and after their recapture, as
    ``torch.cuda.mem_get_info()`` reads them, so a leak across reloads
    shows as a trend (sgl-project/sglang#53817 review measured +26 MiB a
    recapture per rank on DSv4.1, MI350X, TP2). A restore of an engine on
    its baseline recaptures nothing and reads nothing."""
    _device(monkeypatch, 70, 69.5, 69.5, 69)
    scheduler = _scheduler([])
    forward, digest = _stage_identity_forward(tmp_path)

    swapped = _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)
    baseline = _reload(scheduler, tmp_path, job="restore-A1", restore=True)

    assert swapped["device_memory"] == {
        "before": {"free": 70 * GIB, "total": 192 * GIB},
        "after": {"free": int(69.5 * GIB), "total": 192 * GIB},
    }
    assert restored["device_memory"] == {
        "before": {"free": int(69.5 * GIB), "total": 192 * GIB},
        "after": {"free": 69 * GIB, "total": 192 * GIB},
    }
    written = json.loads((tmp_path / "restore-A0" / "a1" / "rank-0.json").read_text())
    assert written["device_memory"] == restored["device_memory"]
    assert baseline["baseline"] is True and "device_memory" not in baseline


def test_a_failed_memory_read_is_named_and_the_swap_serves_on(tmp_path):
    """nexus-compiler#722: the record is evidence, never a gate: a read that
    fails (this fake torch has no ``mem_get_info``) is named in the record
    and the swap reloads as before."""
    record = _reload(_scheduler([]), tmp_path, job="null-1", stock_forward=True)

    assert record["status"] == "reloaded"
    for side in ("before", "after"):
        assert record["device_memory"][side]["error"].startswith("AttributeError(")


def test_a_failed_recapture_records_device_memory_before_it_stops(
    tmp_path, monkeypatch
):
    _device(monkeypatch, 70, 0.5, 0.25)
    scheduler = _scheduler([])
    runner = scheduler.tp_worker.model_runner
    runner.recapture_decode_cuda_graph = lambda: (_ for _ in ()).throw(
        RuntimeError("out of memory")
    )

    with pytest.raises(RuntimeError, match="recapture and its rollback failed"):
        _reload(scheduler, tmp_path, job="null-1", stock_forward=True)

    record = json.loads((tmp_path / "null-1" / "a1" / "rank-0.json").read_text())
    assert record["status"] == "recapture and its rollback failed; engine stopped"
    # Before the first recapture, after it failed, after the rollback's.
    assert record["device_memory"] == {
        "before": {"free": 70 * GIB, "total": 192 * GIB},
        "failed": {"free": GIB // 2, "total": 192 * GIB},
        "after": {"free": GIB // 4, "total": 192 * GIB},
    }


def _fails_once(runner, error="operation not permitted when stream is capturing"):
    """The runner's next decode capture raises, as a capture-unsafe
    candidate's does; the ones after it capture."""
    capture = runner.recapture_decode_cuda_graph
    failed = []

    def once():
        if not failed:
            failed.append(error)
            raise RuntimeError(error)
        return capture()

    runner.recapture_decode_cuda_graph = once


def _hot_reload(scheduler, root, *, job, stopped, gather=None, **request):
    return hot_reload_module.hot_reload(
        scheduler,
        job=job,
        attempt="a1",
        output_dir=root,
        allowed=("sglang.srt.models",),
        rank=0,
        gather=gather or _lockstep(1),
        stop_engine=lambda: stopped.append(True),
        **request,
    )


def test_a_failed_decode_recapture_rolls_back_and_refuses_the_candidate(tmp_path):
    """nexus-compiler#722, after sgl-project/sglang#53817's rollback: a
    candidate whose decode capture fails is undone on every rank and the
    previous forward captured again. The candidate is refused (the route's
    409), and the engine serves on and takes the next swap."""
    calls, stopped = [], []
    scheduler = _scheduler(calls)
    runner = scheduler.tp_worker.model_runner
    model = runner.model
    forward, digest = _stage_identity_forward(tmp_path)
    _fails_once(runner)

    with pytest.raises(RuntimeError, match="recapture failed on the rank group"):
        _hot_reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            stopped=stopped,
            forward=forward,
            forward_sha256=digest,
        )

    record = json.loads((tmp_path / "candidate-b1" / "a1" / "rank-0.json").read_text())
    assert stopped == []
    assert record["status"] == "recapture failed; rolled back"
    assert "operation not permitted" in record["ranks_failed"]["0"]
    assert record["rollback"]["recaptured"] == ["target_decode"]
    assert [status["rank"] for status in record["rollback"]["recapture_group"]] == [
        0,
        1,
    ]
    assert record["forward"]["installed"] is False
    assert "forward" not in vars(model) and model not in forward_module._BOOT_STATES
    assert calls.count("recapture_decode") == 1
    assert runner.decode_cuda_graph_runner is not None
    assert model.forward(1, 2, 3) == ("stock", 1)
    again = _reload(
        scheduler, tmp_path, job="candidate-b2", forward=forward, forward_sha256=digest
    )
    assert again["status"] == "reloaded"


def test_a_failed_recapture_on_a_peer_rolls_back_this_rank_too(tmp_path):
    """The rank group decides together: a capture that failed on rank 1
    alone rolls rank 0's back as well."""
    calls, stopped = [], []
    scheduler = _scheduler(calls)
    forward, digest = _stage_identity_forward(tmp_path)
    failed = []

    def peer_fails_once(value):
        peer = dict(value, rank=1)
        if value.get("schema_version") == constants.RECAPTURE_SCHEMA and not failed:
            failed.append(1)
            peer.update(error="RuntimeError('capture broke')", recaptured=[])
        return [value, peer]

    with pytest.raises(RuntimeError, match="recapture failed on the rank group"):
        _hot_reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            stopped=stopped,
            gather=peer_fails_once,
            forward=forward,
            forward_sha256=digest,
        )

    record = json.loads((tmp_path / "candidate-b1" / "a1" / "rank-0.json").read_text())
    assert stopped == [] and record["status"] == "recapture failed; rolled back"
    assert list(record["ranks_failed"]) == ["1"]
    assert calls.count("recapture_decode") == 2
    assert not forward_module._forward_swap_active(scheduler)


def test_a_failed_prefill_recapture_stops_the_engine_without_a_rollback(tmp_path):
    """Prefill recapture has no safe retry yet (sgl-project/sglang#56483):
    a failed recapture that holds ``target_prefill`` stops the engine, as
    before."""
    calls, stopped = [], []
    scheduler = _scheduler(calls)
    runner = scheduler.tp_worker.model_runner
    runner.prefill_cuda_graph_runner = SimpleNamespace(
        backend=SimpleNamespace(cleanup=lambda: calls.append("release_prefill"))
    )
    runner.init_prefill_cuda_graph = lambda: (_ for _ in ()).throw(
        RuntimeError("prefill capture broke")
    )

    with pytest.raises(RuntimeError, match="recapture failed; engine stopped"):
        _hot_reload(
            scheduler, tmp_path, job="null-1", stopped=stopped, stock_forward=True
        )

    record = json.loads((tmp_path / "null-1" / "a1" / "rank-0.json").read_text())
    assert stopped == [True]
    assert record["recapture_roles"] == ["target_decode", "target_prefill"]
    assert record["status"] == "recapture failed; engine stopped"
    assert "rollback" not in record


def test_a_restore_whose_recapture_fails_still_stops_the_engine(tmp_path):
    """A restore's previous forward is the candidate's: a failed recapture
    there is no candidate's refusal, so the engine stops, as before."""
    calls, stopped = [], []
    scheduler = _scheduler(calls)
    forward, digest = _stage_identity_forward(tmp_path)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    _fails_once(scheduler.tp_worker.model_runner)

    with pytest.raises(RuntimeError, match="recapture failed; engine stopped"):
        _hot_reload(
            scheduler, tmp_path, job="restore-A0", stopped=stopped, restore=True
        )

    record = json.loads((tmp_path / "restore-A0" / "a1" / "rank-0.json").read_text())
    assert stopped == [True] and "rollback" not in record


def test_a_rollback_reads_the_kv_pool_against_the_first_recapture_s(tmp_path):
    """A capture that replaced the KV pool is no rollback's to keep: the
    rollback compares the pool with the one from before the first
    recapture, so the engine stops."""
    stopped = []
    scheduler = _scheduler([])
    runner = scheduler.tp_worker.model_runner
    runner.token_to_kv_pool = first = object()
    capture = runner.recapture_decode_cuda_graph
    replaced = []

    def replacing():
        if not replaced:
            replaced.append(first)
            runner.token_to_kv_pool = object()
            raise RuntimeError("capture broke")
        return capture()

    runner.recapture_decode_cuda_graph = replacing

    with pytest.raises(RuntimeError, match="recapture and its rollback failed"):
        _hot_reload(
            scheduler, tmp_path, job="null-1", stopped=stopped, stock_forward=True
        )

    record = json.loads((tmp_path / "null-1" / "a1" / "rank-0.json").read_text())
    assert stopped == [True]
    assert "target KV pool" in record["ranks_failed"]["0"]


#: nexus-compiler#722 (the user, 2026-12-16): a file whose top-level code
#: stalls, as a stuck build at import would.
STALLS = """\
import sys
import time

sys.modules["nexus_test_stall"].started = True
time.sleep(30)


def forward(self, *args, **kwargs):
    return type(self).forward(self, *args, **kwargs)
"""


def test_a_load_records_its_seconds_and_its_deadline(tmp_path):
    forward, digest = _stage_identity_forward(tmp_path)

    record = _reload(
        _scheduler([]),
        tmp_path,
        job="candidate-b1",
        forward=forward,
        forward_sha256=digest,
    )

    assert constants.LOAD_DEADLINE_S == 60.0
    assert record["load"]["bound_seconds"] == 60.0
    assert 0 <= record["load"]["seconds"] < 5


@pytest.mark.parametrize("stalls", ["every rank", "this rank", "its peer"])
def test_a_load_past_its_deadline_is_refused_on_every_rank(
    tmp_path, monkeypatch, stalls
):
    """nexus-compiler#722: the deadline bounds each rank's load; a rank
    past it fails the swap stage, so every rank refuses the candidate as
    its own failure (the route's 409) and keeps serving, its state as if
    the candidate never loaded."""
    monkeypatch.setattr(hot_reload_module, "LOAD_DEADLINE_S", 0.2)
    library = ModuleType("nexus_test_stall")
    library.started = False
    monkeypatch.setitem(sys.modules, library.__name__, library)
    scheduler = _scheduler([])
    model = scheduler.tp_worker.model_runner.model
    if stalls == "its peer":
        forward, digest = _stage_identity_forward(tmp_path)
    else:
        (tmp_path / "candidates").mkdir()
        (tmp_path / "candidates" / "stalls.py").write_text(STALLS)
        forward = "candidates/stalls.py"
        digest = hashlib.sha256(STALLS.encode()).hexdigest()
    peer_error = (
        "RuntimeError('forward exec failed: TimeoutError: loading the candidate "
        "took longer than 60 s')"
    )

    def gather(value):
        peer = dict(value, rank=1)
        if value.get("stage") == "swap" and stalls != "every rank":
            peer["error"] = peer_error if stalls == "its peer" else None
            peer["forward_installed"] = stalls == "this rank"
        return [value, peer]

    handler = signal.getsignal(signal.SIGALRM)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
            gather=gather,
        )

    assert time.monotonic() - started < 10
    record = json.loads((tmp_path / "candidate-b1" / "a1" / "rank-0.json").read_text())
    if stalls == "its peer":
        assert list(record["ranks_failed"]) == ["1"]
        assert record["ranks_failed"]["1"].startswith(peer_error)
        assert record["load"]["seconds"] < 5
    else:
        assert (
            "loading the candidate took longer than 0.2 s"
            in (record["ranks_failed"]["0"])
        )
        assert 0.2 <= record["load"]["seconds"] < 5
        assert library.started is False
    assert "forward" not in vars(model)
    assert not forward_module._forward_swap_active(scheduler)
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert signal.getsignal(signal.SIGALRM) is handler


def test_a_speculative_engine_recaptures_its_target_graphs_like_the_a2_ranks(
    tmp_path, sglang_graph_modules
):
    """The A2 alpha run (DP2 TP2, speculative, two tokenizer workers).

    l.357, Fig. 3 l.470-474: the swap replaces the target model's forward,
    so recapture covers the graphs that run it, under any speculative
    algorithm (#19)."""
    calls = []
    scheduler = _scheduler(calls, speculative=True)
    draft = scheduler.draft_worker.weight_update_runners()[0][1]
    draft_graph = draft.decode_cuda_graph_runner
    topology = topology_module.engine_topology(
        scheduler, _a2_parallel(), tokenizer_workers=2
    )
    recorded = [json.loads((A2 / f"rank-{rank}.json").read_text()) for rank in (0, 1)]

    counts = (
        "global_rank_count",
        "global_dp_size",
        "tokenizer_worker_num",
        "attn_dp_size",
        "tp_size",
        "draft_runners",
    )
    assert {key: topology[key] for key in counts} == {
        key: recorded[0]["topology"][key] for key in counts
    }
    assert topology["speculative"] is True
    assert topology["kind"] == "colocated_attention_dp"
    # SGLang's control plane reaches every leader; the adapter no longer
    # counts RPC roots of its own.
    assert "control_rpc_fanout" not in topology

    record = _reload(
        scheduler,
        tmp_path,
        job="null-1",
        stock_forward=True,
        recapture_roles=("target_verify",),
        topology=topology,
        leader_count=2,
        gather=_lockstep(1),
    )

    assert record["recaptured"] == ["target_verify"]
    assert record["recapture_phases"] == ["target:0:decode"]
    assert calls.count("recapture_decode") == 1
    assert draft.decode_cuda_graph_runner is draft_graph
    assert sglang_graph_modules == []
    assert record["kv_pools"]["before"] == record["kv_pools"]["after"]
    assert set(record["kv_pools"]["before"]) == {
        "target_pool",
        "target_allocator",
        "draft_pool",
        "draft_allocator",
        "shared_target_pool",
        "shared_target_allocator",
    }


def test_any_speculative_algorithm_is_accepted_and_draft_roles_are_unknown(tmp_path):
    """Neither the algorithm nor a draft role is named in the engine control:
    the candidate replaces the target forward only (l.357; R3, R4)."""
    scheduler = _scheduler([], speculative=True)
    scheduler.spec_algorithm.is_dspark = lambda: False

    assert graphs._resolve_recapture_roles(scheduler, None) == (
        "target_decode",
        "target_verify",
    )
    for role in ("dspark_draft_decode", "dspark_draft_prefill", "dflash_draft_decode"):
        with pytest.raises(errors.Refused, match="unknown recapture roles"):
            graphs._resolve_recapture_roles(scheduler, (role,))


def test_the_kv_snapshot_reads_the_draft_runner_sglang_reports():
    """A draft recapture replacing target-shared KV storage is caught only
    if the snapshot sees the draft runner's pool (#19: no algorithm name)."""
    scheduler = _scheduler([], speculative=True)
    target = scheduler.tp_worker.model_runner
    draft = scheduler.draft_worker.weight_update_runners()[0][1]
    target.token_to_kv_pool = draft.token_to_kv_pool

    snapshot = kv_pool.kv_pool_snapshot(scheduler)

    assert snapshot["shared_target_pool"] is True
    assert snapshot["draft_pool"]["object_id"] == id(draft.token_to_kv_pool)


def test_a_speculative_decode_role_needs_its_verify_role():
    """Under speculative decoding one graph owner serves decode and verify."""
    scheduler = _scheduler([], speculative=True)

    with pytest.raises(errors.Refused, match="requires explicit target_verify"):
        graphs._resolve_recapture_roles(scheduler, ("target_decode",))
    assert graphs._resolve_recapture_roles(_scheduler([]), ("target_decode",)) == (
        "target_decode",
    )


def test_dropping_the_target_graph_keeps_the_draft_graph_a_pool_owner():
    """A draft graph that shares the graph pool keeps the pool alive while
    the target's decode graph is released (SGLang's single global pool)."""
    scheduler = _scheduler([], speculative=True)
    draft = scheduler.draft_worker.weight_update_runners()[0][1]

    owners = graphs._scheduler_pool_owners(
        scheduler, {"target_decode", "target_verify"}
    )

    assert owners == [draft.decode_cuda_graph_runner]


def test_the_a2_opening_restore_is_the_served_baseline(tmp_path):
    """A restore before any swap answers ``baseline`` and no collective."""
    scheduler = _scheduler([])
    gathered = []

    record = _reload(
        scheduler,
        tmp_path,
        job="restore-A0",
        restore=True,
        gather=lambda value: gathered.append(value) or [value],
    )

    recorded = json.loads((A2 / "rank-0.json").read_text())
    assert gathered == []
    for key in ("status", "baseline", "restore", "recaptured", "seconds"):
        assert record[key] == recorded[key]


@pytest.mark.parametrize(
    "body, message",
    [
        ({"job": "j", "forward": "/tmp/f.py", "forward_sha256": "0" * 64}, "relative"),
        ({"job": "j", "forward": "../f.py", "forward_sha256": "0" * 64}, "relative"),
        ({"job": "j", "modules": {"m": "0" * 64}}, "unknown keys: modules"),
        ({"job": "j", "stock_forward": True, "restore": True}, "takes no"),
        ({"job": "j"}, "names a forward"),
    ],
)
def test_the_route_takes_one_forward_and_nothing_else(body, message):
    with pytest.raises(ValueError, match=message):
        request_module.parse_request(body)


def test_the_route_reads_a_forward_a_stock_forward_and_a_restore():
    digest = "a" * 64
    assert request_module.parse_request(
        {
            "job": "c",
            "forward": "f.py",
            "forward_sha256": digest,
            "recapture_roles": ["target_verify", "target_decode"],
        }
    ) == ("c", "f.py", digest, False, ("target_decode", "target_verify"))
    assert request_module.parse_request({"job": "n", "stock_forward": True}) == (
        "n",
        None,
        None,
        False,
        None,
    )
    assert request_module.parse_request({"job": "r", "restore": True}) == (
        "r",
        None,
        None,
        True,
        None,
    )


def control_gather(value):
    """Stands in for SGLang's control_request_all_gather_object."""
    return [value]


#: SGLang's TP group, as get_tp_group returns it: two ranks.
TP_GROUP = SimpleNamespace(world_size=2, cpu_group=object())


def tp_all_gather_object(gathered, value, *, group):
    """Stands in for torch's all_gather_object over the TP group, whose
    other rank reported what this one did."""
    assert group is TP_GROUP.cpu_group
    gathered[:] = [value, value]


def _scheduler_hook(tmp_path, published=None, wait=None, scheduler=None):
    """Run install()'s scheduler hook on a one-rank WORLD whose parallel
    context publishes ``published`` (by default that same WORLD); returns
    the hot_reload calls of one forward RPC."""
    published = _world() if published is None else published
    hooks, reloads = {}, []
    registry = SimpleNamespace(
        register=lambda target, hook, kind: hooks.setdefault(target, hook)
    )
    distributed = ModuleType("torch.distributed")
    distributed.get_world_size = lambda *, group: 1
    distributed.get_rank = lambda *, group: 0
    distributed.all_gather_object = tp_all_gather_object
    torch = ModuleType("torch")
    torch.distributed = distributed
    modules = {
        "torch": torch,
        "torch.distributed": distributed,
        "sglang.srt.plugins": ModuleType("sglang.srt.plugins"),
        "sglang.srt.plugins.hook_registry": SimpleNamespace(
            HookRegistry=registry,
            HookType=SimpleNamespace(AFTER="after", BEFORE="before", AROUND="around"),
        ),
        "sglang.srt.runtime_context": SimpleNamespace(
            get_parallel=lambda: SimpleNamespace(
                **{
                    "tp_size": 1,
                    "attn_tp_size": 1,
                    "attn_dp_size": 1,
                    "dp_size": 1,
                    "pp_size": 1,
                    "nnodes": 1,
                    **published,
                }
            ),
            get_serving=lambda: SimpleNamespace(tokenizer_worker_num=1),
        ),
        "sglang.srt.distributed.communication_op": SimpleNamespace(
            control_request_all_gather_object=control_gather
        ),
        "sglang.srt.distributed.parallel_state": SimpleNamespace(
            get_tp_group=lambda: TP_GROUP
        ),
    }
    scheduler = _scheduler([]) if scheduler is None else scheduler
    scheduler.tp_cpu_group = object()
    scheduler.forward_ct = 0
    scheduler.run_batch = lambda batch: batch
    scheduler.on_idle = lambda: None
    scheduler.wait_for_launched_forward = wait or (lambda: None)
    with (
        patch.dict(sys.modules, modules),
        patch.dict(os.environ, {constants.OUTPUT_DIR_ENV: str(tmp_path)}),
        patch.object(plugin, "_installed", False),
        patch.object(
            plugin, "hot_reload", lambda *args, **kwargs: reloads.append(kwargs)
        ),
    ):
        plugin.install()
        hooks[constants._SCHEDULER_INIT_TARGET](None, scheduler)
        getattr(scheduler, constants.RPC_METHOD)(
            job="null-1", attempt="a1", stock_forward=True
        )
    return reloads


def test_the_scheduler_hook_binds_the_forward_rpc(tmp_path):
    """install() registers the hook that binds the RPC on each scheduler."""
    [call] = _scheduler_hook(tmp_path)
    assert call["stock_forward"] is True
    assert call["job"] == "null-1"
    assert call["pre_error"] is None
    assert constants.HTTP_APP_PATH == "compiler_adapter.http_app:app"


def test_the_swap_agrees_over_sglang_s_tp_group(tmp_path):
    # Every rank the recapture's collectives span is in the TP group; under
    # local control broadcast SGLang's control gather spans one DP shard
    # (sonle5/nexus-compiler#823). Under pp>1 the TP group is one stage's:
    # SGLang runs a control request one stage at a time and folds the
    # stages' verdicts, and a WORLD gather would wait on stages that have
    # not received it.
    [call] = _scheduler_hook(tmp_path)
    assert call["gather"]("ready") == ["ready", "ready"]


def test_a_failed_wait_still_enters_the_swap_s_gathers(tmp_path):
    # A rank that raised before hot_reload and went straight to the reply
    # gather would leave its peers in the prepare gather; its error is the
    # prepare stage's instead.
    def wait():
        raise RuntimeError("launched forward failed")

    [call] = _scheduler_hook(tmp_path, wait=wait)
    assert str(call["pre_error"]) == "launched forward failed"


def _capable_scheduler():
    scheduler = _scheduler([])
    scheduler.draft_worker = SimpleNamespace(
        _proposer=SimpleNamespace(propose=lambda *, batch, **kwargs: None),
        _verify_executor=SimpleNamespace(
            accept_and_finalize=lambda **kwargs: None
        ),
        _simulate_acc_len=1.0,
    )
    return scheduler


def test_the_scheduler_hook_records_no_text_replay_without_the_hook_point(tmp_path):
    _scheduler_hook(tmp_path)
    record = json.loads(text_replay.capability_path(tmp_path, 0).read_text())
    assert record[constants.REPLAYS_TEXT] is None


def test_the_scheduler_hook_records_no_text_replay_without_forced_acceptance(tmp_path):
    scheduler = _capable_scheduler()
    scheduler.draft_worker._simulate_acc_len = 0.0
    _scheduler_hook(tmp_path, scheduler=scheduler)
    record = json.loads(text_replay.capability_path(tmp_path, 0).read_text())
    assert record[constants.REPLAYS_TEXT] is None
    assert not hasattr(scheduler.draft_worker, "_compiler_replay_text_installed")


def test_the_scheduler_hook_installs_text_replay_and_records_its_key(tmp_path):
    scheduler = _capable_scheduler()
    _scheduler_hook(tmp_path, scheduler=scheduler)
    record = json.loads(text_replay.capability_path(tmp_path, 0).read_text())
    assert record[constants.REPLAYS_TEXT] == constants.REPLAY_TEXT_KEY
    assert getattr(scheduler.draft_worker, "_compiler_replay_text_installed") is True


def test_two_dp_ranks_record_text_replay_at_their_own_ranks(tmp_path):
    for dp_rank in (0, 1):
        published = {**_world(dp_ranks=2), "dp_size": 2, "dp_rank": dp_rank}
        published["tp_group"] = SimpleNamespace(first_rank=0)
        _scheduler_hook(tmp_path, published, scheduler=_capable_scheduler())
    assert text_replay.declared_replay_key(tmp_path, 2) == constants.REPLAY_TEXT_KEY


def test_an_error_before_the_swap_fails_prepare_and_swaps_nothing(tmp_path):
    # hot_reload is where a pre_error takes effect: the prepare gather
    # carries it to every rank, and nothing is installed.
    scheduler = _scheduler([])
    model = scheduler.tp_worker.model_runner.model
    stages = []

    def gather(value):
        stages.append((value["stage"], value["error"]))
        return [value]

    with pytest.raises(RuntimeError, match="prepare failed"):
        _reload(
            scheduler,
            tmp_path,
            job="j",
            gather=gather,
            stock_forward=True,
            pre_error=RuntimeError("launched forward failed"),
        )
    assert stages == [("prepare", repr(RuntimeError("launched forward failed")))]
    assert "forward" not in vars(model)


def test_an_error_before_a_baseline_restore_is_raised_not_reloaded(tmp_path):
    # A restore of an engine already on its baseline enters no gather, so
    # the pre_error is raised as it is; it is never written as reloaded.
    scheduler = _scheduler([])
    failure = RuntimeError("launched forward failed")
    with pytest.raises(RuntimeError) as raised:
        _reload(scheduler, tmp_path, job="r", restore=True, pre_error=failure)
    assert raised.value is failure
    assert not (tmp_path / "r" / "a1" / "rank-0.json").exists()


def _status(rank):
    return {
        "schema_version": records.TRANSACTION_SCHEMA,
        "stage": "prepare",
        "rank": rank,
        "topology": {"kind": "single_rank"},
        "recapture_roles": [],
        "leader_count": 2,
    }


def test_the_group_accepts_run_wide_ranks_from_a_dp_replica(tmp_path):
    # dp_size=2 without attention DP: replica 1's TP group holds run-wide
    # ranks 2 and 3, which are positions 0 and 1 of the control gather.
    statuses = [_status(2), _status(3)]
    assert (
        records._transaction_group_failures(
            statuses,
            stage="prepare",
            topology={"kind": "single_rank"},
            leader_count=2,
        )
        == {}
    )


def test_the_group_refuses_two_members_reporting_one_rank(tmp_path):
    failures = records._transaction_group_failures(
        [_status(2), _status(2)],
        stage="prepare",
        topology={"kind": "single_rank"},
        leader_count=2,
    )
    assert failures == {2: "rank 2 reported by 2 group members"}


def _rpc_hook(tmp_path, *, gathered, reload=None, parallel=None):
    """install()'s handle_rpc_request hook, on a scheduler whose RPC method
    is bound, with SGLang's control gather replaced by ``gathered``."""
    hooks, waits, sent = {}, [], []
    registry = SimpleNamespace(
        register=lambda target, hook, kind: hooks.setdefault(target, hook)
    )
    parallel = parallel or SimpleNamespace(
        tp_size=1, attn_tp_size=1, attn_dp_size=1, dp_size=1, pp_size=1, **_world()
    )
    distributed = ModuleType("torch.distributed")
    distributed.get_world_size = lambda *, group: parallel.launch_world_size
    distributed.get_rank = lambda *, group: parallel.launch_world_rank
    torch = ModuleType("torch")
    torch.distributed = distributed

    def gather(error):
        sent.append(error)
        return gathered(error)

    modules = {
        "torch": torch,
        "torch.distributed": distributed,
        "sglang.srt.plugins": ModuleType("sglang.srt.plugins"),
        "sglang.srt.plugins.hook_registry": SimpleNamespace(
            HookRegistry=registry,
            HookType=SimpleNamespace(AFTER="after", BEFORE="before", AROUND="around"),
        ),
        "sglang.srt.runtime_context": SimpleNamespace(
            get_parallel=lambda: parallel,
            get_serving=lambda: SimpleNamespace(tokenizer_worker_num=1),
        ),
        "sglang.srt.distributed.communication_op": SimpleNamespace(
            control_request_all_gather_object=gather
        ),
        "sglang.srt.distributed.parallel_state": SimpleNamespace(
            get_tp_group=lambda: TP_GROUP
        ),
        "sglang.srt.managers.io_struct": SimpleNamespace(RpcReqOutput=SimpleNamespace),
    }
    scheduler = _scheduler([])
    scheduler.tp_cpu_group = object()
    scheduler.forward_ct = 0
    scheduler.run_batch = lambda batch: batch
    scheduler.on_idle = lambda: None
    scheduler.wait_for_launched_forward = lambda: waits.append(True)
    with (
        patch.dict(sys.modules, modules),
        patch.dict(os.environ, {constants.OUTPUT_DIR_ENV: str(tmp_path)}),
        patch.object(plugin, "_installed", False),
        patch.object(plugin, "hot_reload", reload or (lambda *args, **kwargs: None)),
    ):
        plugin.install()
        hooks[constants._SCHEDULER_INIT_TARGET](None, scheduler)
        hook = hooks[constants._HANDLE_RPC_TARGET]

        def call(method, parameters):
            request = SimpleNamespace(method=method, parameters=parameters)
            return hook(lambda *args: ("sglang", args), scheduler, request)

        yield SimpleNamespace(call=call, waits=waits, sent=sent, scheduler=scheduler)


def test_the_rpc_hook_runs_the_swap_and_gathers_every_ranks_answer(tmp_path):
    reloads = []
    for hook in _rpc_hook(
        tmp_path,
        gathered=lambda error: [error, None],
        reload=lambda *args, **kwargs: reloads.append(kwargs),
    ):
        reply = hook.call(
            constants.RPC_METHOD, {"job": "j", "attempt": "a", "stock_forward": True}
        )
    assert reply.success is True and reply.message == ""
    assert hook.waits == [True]
    assert hook.sent == [None]
    [call] = reloads
    assert (call["job"], call["attempt"], call["stock_forward"]) == ("j", "a", True)


def test_the_rpc_hook_merges_errors_from_every_leader(tmp_path):
    # Under --enable-dp-attention-local-control-broadcast SGLang sends the
    # request to every DP leader itself; each rank's error comes back
    # through the control gather, deduplicated, and nothing here counts
    # leaders or addresses ranks.
    def boom(*args, **kwargs):
        raise RuntimeError("rank 0 failed")

    parallel = SimpleNamespace(
        tp_size=2,
        attn_tp_size=1,
        attn_dp_size=2,
        dp_size=1,
        pp_size=1,
        attn_dp_rank=0,
        enable_dp_attention_local_control_broadcast=True,
        **_world(width=2),
    )
    for hook in _rpc_hook(
        tmp_path,
        gathered=lambda error: [error, "rank 1 failed", error],
        reload=boom,
        parallel=parallel,
    ):
        reply = hook.call(constants.RPC_METHOD, {"job": "j", "attempt": "a"})
    assert reply.success is False
    assert reply.message == "rank 0 failed; rank 1 failed"
    assert hook.sent == ["rank 0 failed"]


def test_the_rpc_hook_leaves_every_other_method_to_sglang(tmp_path):
    for hook in _rpc_hook(tmp_path, gathered=lambda error: [error]):
        answer = hook.call("update_weights", {"x": 1})
    assert answer[0] == "sglang"
    assert answer[1][0] is hook.scheduler
    assert hook.waits == [] and hook.sent == []


ALPHA_RESTORE = (
    FIXTURES
    / "tiers_alpha_20261121"
    / "engines"
    / "dsv41"
    / "jobs"
    / "job-fef8c9c033cf45e995acbd04ce910c5c"
    / "result.json"
)


def _ack(output_dir, rank, paused=True):
    """Rank ``rank``'s step loop publishing its ack, as _write_step_progress
    does after each step."""
    ack = progress._pending_prepare(SimpleNamespace(), output_dir)
    records._write_record(
        output_dir / "progress" / f"rank-{rank}.json",
        {"rank": rank, "paused": paused, "prepared": ack},
    )


def test_prepare_commits_only_when_every_rank_acked(tmp_path):
    """l.356-357, Fig. 3: the swap is a collective on every rank. Alpha's
    fast-tier restore prepared ranks 0-3 before committing; with rank 3
    silent the owner refuses before sending anything."""
    restore = json.loads(ALPHA_RESTORE.read_text())["restore"]
    op, ranks = restore["prepared"]["op"], restore["expected_ranks"]
    assert restore["prepared"]["prepared"] == ranks == [0, 1, 2, 3]
    progress.request_prepare(tmp_path, op)
    for rank in ranks[:-1]:
        _ack(tmp_path, rank)
    with pytest.raises(
        errors.ControlRefusal, match=r"ranks \[3\] of \[0, 1, 2, 3\] did not"
    ):
        progress.await_prepared(
            tmp_path, ranks, op, timeout_seconds=0, sleep=lambda _: None
        )
    _ack(tmp_path, ranks[-1])
    assert (
        progress.await_prepared(
            tmp_path, ranks, op, timeout_seconds=0, sleep=lambda _: None
        )
        == restore["prepared"]
    )


def test_an_ack_from_a_rank_sglang_has_not_paused_does_not_count(tmp_path):
    # The tokenizer's pause_generation returns once the request is sent;
    # a rank that acks before its scheduler took the pause may still enter
    # a batch beside the commit.
    progress.request_prepare(tmp_path, "op-1")
    _ack(tmp_path, 0)
    _ack(tmp_path, 1, paused=False)
    with pytest.raises(errors.ControlRefusal, match=r"ranks \[1\] of \[0, 1\]"):
        progress.await_prepared(
            tmp_path, [0, 1], "op-1", timeout_seconds=0, sleep=lambda _: None
        )


def test_a_paused_loop_acks_from_its_iteration_counter(tmp_path):
    """A paused PP disaggregation loop runs no batch and, while its queues
    hold the requests an in_place pause keeps, never reaches on_idle(). It
    still counts each pass through increment_scheduler_iterations(), so the
    ack comes from there, and only while SGLang's own pause_state says
    paused."""
    passes = []
    scheduler = SimpleNamespace(
        forward_ct=7,
        is_fully_idle=lambda: False,
        increment_scheduler_iterations=lambda: passes.append(True),
        pause_state=SimpleNamespace(paused=False),
    )
    progress.install_forward_progress_writer(
        scheduler, output_dir=tmp_path, rank=3, pid=1
    )
    progress.request_prepare(tmp_path, "op-1")
    record = tmp_path / "progress" / "rank-3.json"

    scheduler.increment_scheduler_iterations()
    assert passes == [True] and not record.exists()

    scheduler.pause_state.paused = True
    scheduler.increment_scheduler_iterations()
    assert len(passes) == 2
    assert json.loads(record.read_text())["forward_ct"] == 7
    assert json.loads(record.read_text())["paused"] is True
    assert progress.await_prepared(
        tmp_path, [3], "op-1", timeout_seconds=0, sleep=lambda _: None
    ) == {"op": "op-1", "prepared": [3]}


INTERVAL_NS = int(constants.PROGRESS_INTERVAL_S * 1e9)


def _throttled(tmp_path, monkeypatch):
    """A rank with the progress writer installed, on a clock the test moves.

    Returns the scheduler, its idle flag, the clock, the progress records
    written and the times the prepare request was checked.
    """
    clock = [10**12]
    monkeypatch.setattr(
        progress,
        "time",
        SimpleNamespace(
            monotonic_ns=lambda: clock[0], monotonic=lambda: clock[0] / 1e9
        ),
    )
    written, checked = [], []
    write, pending = progress._write_record, progress._pending_prepare

    def counted_write(path, record):
        if path.name == "rank-0.json":
            written.append(record)
        write(path, record)

    def counted_pending(scheduler, output_dir):
        checked.append(clock[0])
        return pending(scheduler, output_dir)

    monkeypatch.setattr(progress, "_write_record", counted_write)
    monkeypatch.setattr(progress, "_pending_prepare", counted_pending)
    idle = SimpleNamespace(value=False)
    scheduler = SimpleNamespace(
        forward_ct=0,
        is_fully_idle=lambda: idle.value,
        pause_state=SimpleNamespace(paused=False),
        on_idle=lambda: None,
        increment_scheduler_iterations=lambda: None,
    )

    def run_batch(batch):
        scheduler.forward_ct += 1

    scheduler.run_batch = run_batch
    progress.install_forward_progress_writer(
        scheduler, output_dir=tmp_path, rank=0, pid=1
    )
    return scheduler, idle, clock, written, checked


def test_a_stepping_rank_rewrites_its_record_at_most_once_per_interval(
    tmp_path, monkeypatch
):
    """sonle5/sglang#37: on NFS every rewrite is a round trip, and run_batch
    fires on every step. A serving step also never checks the prepare
    request, since only a paused rank's ack counts."""
    scheduler, _, clock, written, checked = _throttled(tmp_path, monkeypatch)
    start = clock[0]
    for _ in range(5):
        scheduler.run_batch(None)
        clock[0] += INTERVAL_NS // 10
    clock[0] = start + INTERVAL_NS - 1
    scheduler.run_batch(None)
    assert [record["forward_ct"] for record in written] == [1]
    clock[0] = start + INTERVAL_NS
    scheduler.run_batch(None)
    assert [record["forward_ct"] for record in written] == [1, 7]
    assert json.loads((tmp_path / "progress" / "rank-0.json").read_text())[
        "forward_ct"
    ] == 7
    assert checked == []


def test_a_change_of_idle_paused_or_prepare_op_is_written_at_once(
    tmp_path, monkeypatch
):
    scheduler, idle, clock, written, checked = _throttled(tmp_path, monkeypatch)
    scheduler.run_batch(None)
    clock[0] += 1
    idle.value = True
    scheduler.on_idle()
    assert [(record["idle"], record["paused"]) for record in written] == [
        (False, False),
        (True, False),
    ]
    # An idle rank stands still, so only the interval refreshes its record:
    # the relay gate reads a fresh one as proof the rank is not wedged.
    went_idle = clock[0]
    clock[0] = went_idle + INTERVAL_NS - 1
    scheduler.on_idle()
    assert len(written) == 2
    clock[0] = went_idle + INTERVAL_NS
    scheduler.on_idle()
    assert len(written) == 3 and written[-1]["monotonic_ns"] == went_idle + INTERVAL_NS
    assert checked == []

    clock[0] += 1
    scheduler.pause_state.paused = True
    scheduler.increment_scheduler_iterations()
    assert written[-1]["paused"] is True and "prepared" not in written[-1]
    clock[0] += 1
    progress.request_prepare(tmp_path, "op-1")
    scheduler.increment_scheduler_iterations()
    assert written[-1]["prepared"] == {"op": "op-1", "monotonic_ns": clock[0]}
    assert len(written) == 5 and len(checked) == 2

    clock[0] += 1
    scheduler.pause_state.paused = False
    scheduler.on_idle()
    assert written[-1]["paused"] is False and "prepared" not in written[-1]
    clock[0] += INTERVAL_NS
    scheduler.on_idle()
    scheduler.run_batch(None)
    assert len(written) == 7 and len(checked) == 2


def test_quiesce_prepare_and_the_relay_gate_read_the_throttled_records(
    tmp_path, monkeypatch
):
    scheduler, idle, clock, _, _ = _throttled(tmp_path, monkeypatch)

    def loop(seconds):
        """The scheduler's loop for ``seconds``, one pass a millisecond."""
        for _ in range(round(seconds * 1000)):
            clock[0] += 1_000_000
            if scheduler.pause_state.paused:
                scheduler.increment_scheduler_iterations()
            elif idle.value:
                scheduler.on_idle()
            else:
                scheduler.run_batch(None)

    loop(0.5)
    # The route's swap: SGLang pauses in place (the batch stays), quiesce
    # and prepare read the records, the commit goes out, generation resumes.
    scheduler.pause_state.paused = True
    stepped = scheduler.forward_ct
    assert progress.verify_quiesced(tmp_path, [0], sleep=loop) == {0: stepped}
    assert progress.await_prepared(tmp_path, [0], "op-1", sleep=loop) == {
        "op": "op-1",
        "prepared": [0],
    }
    progress.clear_prepare_request(tmp_path)
    baseline = relay.read_forward_progress(tmp_path, range(1))
    acknowledged = clock[0]
    scheduler.pause_state.paused = False
    idle.value = True
    loop(0.001)

    def gate():
        return asyncio.run(
            relay._gate_on_forward_progress(
                output_dir=tmp_path,
                ranks=1,
                baseline=baseline,
                acknowledged_after_ns=acknowledged,
                timeout_seconds=0,
            )
        )

    assert gate()["evidence"] == {"0": "fresh_idle"}
    # A collective RPC sent to an idle, unpaused engine (flush_cache)
    # changes no state, so only the interval's rewrite can prove the rank
    # left the barrier.
    baseline = relay.read_forward_progress(tmp_path, range(1))
    acknowledged = clock[0]
    loop(constants.PROGRESS_INTERVAL_S / 2)
    with pytest.raises(errors.ControlDeliveryError, match="rank 0 did not step"):
        gate()
    loop(constants.PROGRESS_INTERVAL_S / 2)
    assert gate()["evidence"] == {"0": "fresh_idle"}
    assert scheduler.forward_ct == stepped


class Attention:
    def __init__(self):
        self.alt_streams = None
        self.scale = 1.0
        self._forward_hooks = {}


class Layered(Model):
    """A served model with a submodule, as ``torch.nn.Module`` lists it."""

    def __init__(self):
        super().__init__()
        self.self_attn = Attention()

    def named_modules(self):
        return [("", self), ("self_attn", self.self_attn)]


LEAKY_FORWARD = """\
import sys

library = sys.modules["nexus_test_fused_moe"]
stock_cfgs = library.get_2stage_cfgs


def tuned_cfgs(*args):
    return ("tuned",) + stock_cfgs(*args)


library.get_2stage_cfgs = tuned_cfgs
library.cfg_2stages = {"tuned": 1}
library.added_by_candidate = True
library.inner = sys.modules["nexus_test_inner"] = type(sys)("replaced")
import nexus_test_first_import
nexus_test_first_import.patched = True


def forward(self, *args, **kwargs):
    self.self_attn.alt_streams = ("stream-1", "stream-2")
    self.self_attn.bound = True
    self.self_attn._forward_hooks["candidate"] = print
    self.self_attn.scale = float("1.0")
    type(self.self_attn).fused = True
    return type(self).forward(self, *args, **kwargs)
"""


def test_a_restore_returns_what_the_candidate_set_outside_its_forward(
    tmp_path, monkeypatch
):
    """Fig. 3 l.473-479: restore, unload modules, recapture (#243). The
    stage-2 candidates bound ``self_attn.alt_streams`` and wrapped aiter's
    ``get_2stage_cfgs``; the restore leaves neither, and says which it
    returned."""
    library = ModuleType("nexus_test_fused_moe")

    def get_2stage_cfgs(*args):
        return ("stock",)

    library.get_2stage_cfgs = get_2stage_cfgs
    library.cfg_2stages = None
    library.inner = inner = ModuleType("nexus_test_inner")
    monkeypatch.setitem(sys.modules, library.__name__, library)
    monkeypatch.setitem(sys.modules, inner.__name__, inner)
    monkeypatch.delattr(Attention, "fused", raising=False)
    scheduler, model, relative, digest = _leaky_candidate(tmp_path, monkeypatch)
    scale = model.self_attn.scale

    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=relative, forward_sha256=digest
    )
    assert library.get_2stage_cfgs() == ("tuned", "stock")
    model.forward(1, 2, 3)
    assert model.self_attn.alt_streams == ("stream-1", "stream-2")
    assert model.self_attn.scale == scale

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert library.get_2stage_cfgs is get_2stage_cfgs
    assert library.cfg_2stages is None
    # #246 re-review N1: a module value rebound and a module replaced in
    # sys.modules are put back. N3: names added to a module or to
    # sys.modules are kept and named, since the engine's runtime adds them
    # too; a first import stays loaded (#247).
    assert library.inner is inner
    assert sys.modules["nexus_test_inner"] is inner
    assert library.added_by_candidate is True
    assert "nexus_test_first_import" in sys.modules
    assert model.self_attn.alt_streams is None
    assert model.self_attn.scale is scale
    assert model.self_attn._forward_hooks == {}
    assert not hasattr(Attention, "fused")
    assert "bound" not in vars(model.self_attn)
    assert "forward" not in vars(model)
    assert not hasattr(model, constants.BASELINE_FORWARD_ATTR)
    # #247 (b): the stock forward's call log is held by the model, so the
    # call the candidate served is returned with it.
    assert sorted(restored["forward"]["boot_state_returned"]) == sorted(
        [
            "model.calls.0",
            "model.self_attn._forward_hooks.candidate",
            "model.self_attn.alt_streams",
            "model.self_attn.bound",
            "model.self_attn.scale",
            f"{__name__}.Attention.fused",
            "nexus_test_fused_moe.cfg_2stages",
            "nexus_test_fused_moe.get_2stage_cfgs",
            "nexus_test_fused_moe.inner",
            "sys.modules.nexus_test_inner",
        ]
    )
    kept = restored["forward"]["boot_state_kept"]
    assert {
        "nexus_test_fused_moe.added_by_candidate",
        "sys.modules.nexus_test_first_import",
    } <= set(kept)


def test_a_restore_keeps_what_the_engine_added_while_the_candidate_served(
    tmp_path, monkeypatch
):
    """#246 re-review N3: the engine's runtime adds module globals (a
    ``torch.compile`` recompile's ``__compiled_fn_*``) and first-imports
    modules (one registering a torch library cannot be imported twice)
    while a candidate serves. The restore keeps both, so the engine's next
    call and import still work."""
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "nexus_test_engine_ops.py").write_text(
        "import sys\n"
        "registered = sys.modules['nexus_test_registry']\n"
        "if 'ops' in registered.done:\n"
        "    raise RuntimeError('Only a single TORCH_LIBRARY can be used')\n"
        "registered.done.add('ops')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "lib"))
    monkeypatch.delitem(sys.modules, "nexus_test_engine_ops", raising=False)
    registry = ModuleType("nexus_test_registry")
    registry.done = set()  # held state, as torch keeps its libraries
    helper = ModuleType("nexus_test_engine_helper")
    helper.compiled = lambda: helper.__compiled_fn_3()
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    scheduler = _scheduler([])
    forward, digest = _stage_identity_forward(tmp_path)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    helper.__compiled_fn_3 = lambda: "recompiled"
    import nexus_test_engine_ops  # noqa: F401

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert helper.compiled() == "recompiled"
    import nexus_test_engine_ops  # noqa: F401,F811

    assert restored["forward"]["boot_state_returned"] == []
    assert {
        "nexus_test_engine_helper.__compiled_fn_3",
        "sys.modules.nexus_test_engine_ops",
    } <= set(restored["forward"]["boot_state_kept"])


def _leaky_candidate(root, monkeypatch):
    (root / "lib").mkdir()
    (root / "lib" / "nexus_test_first_import.py").write_text("")
    monkeypatch.syspath_prepend(str(root / "lib"))
    monkeypatch.delitem(sys.modules, "nexus_test_first_import", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "nexus_test_inner",
        sys.modules.get("nexus_test_inner", ModuleType("nexus_test_inner")),
    )
    scheduler = _scheduler([])
    model = scheduler.tp_worker.model_runner.model = Layered()
    relative = "candidates/leaky.py"
    (root / "candidates").mkdir()
    (root / relative).write_text(LEAKY_FORWARD)
    digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    return scheduler, model, relative, digest


def test_a_restore_that_a_rank_fails_puts_the_candidate_state_back(
    tmp_path, monkeypatch
):
    """A failed restore undoes itself on every rank, so the candidate keeps
    serving as it was, and a later restore still returns its boot state."""
    library = ModuleType("nexus_test_fused_moe")
    library.get_2stage_cfgs = stock = lambda *args: ("stock",)
    monkeypatch.setitem(sys.modules, library.__name__, library)
    monkeypatch.delattr(Attention, "fused", raising=False)
    scheduler, model, relative, digest = _leaky_candidate(tmp_path, monkeypatch)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=relative, forward_sha256=digest
    )
    model.forward(1, 2, 3)
    tuned = library.get_2stage_cfgs

    def gather(value):
        peer = dict(value, rank=1)
        if value.get("stage") == "swap":
            peer["forward_installed"] = True
        return [value, peer]

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(scheduler, tmp_path, job="restore-A0", restore=True, gather=gather)

    assert library.get_2stage_cfgs is tuned
    assert model.self_attn.alt_streams == ("stream-1", "stream-2")
    assert hasattr(model, constants.BASELINE_FORWARD_ATTR)

    _reload(scheduler, tmp_path, job="restore-A1", restore=True)

    assert library.get_2stage_cfgs is stock
    assert model.self_attn.alt_streams is None


def test_a_restore_leaves_the_adapters_own_modules(tmp_path, monkeypatch):
    """The control plugin's own state (this module's ``_BOOT_STATES``, a
    compiler_adapter module first imported while the candidate served) is not
    the candidate's, so the restore neither puts it back nor unloads it
    (#246 re-review T6), nor puts back one it replaced."""
    monkeypatch.setitem(
        sys.modules,
        "compiler_adapter.nexus_test_replaced",
        ModuleType("compiler_adapter.nexus_test_replaced"),
    )
    held = ModuleType("compiler_adapter.nexus_test_held")
    held.tier = "boot"
    monkeypatch.setitem(sys.modules, held.__name__, held)
    scheduler = _scheduler([])
    forward, digest = _stage_identity_forward(tmp_path)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    held.tier = "served"
    own = ModuleType("compiler_adapter.nexus_test_own")
    monkeypatch.setitem(sys.modules, own.__name__, own)
    replaced = sys.modules["compiler_adapter.nexus_test_replaced"] = ModuleType(
        "compiler_adapter.nexus_test_replaced"
    )
    monkeypatch.setattr(plugin, "nexus_test_own", True, raising=False)

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert restored["forward"]["boot_state_returned"] == []
    assert sys.modules[own.__name__] is own
    assert sys.modules["compiler_adapter.nexus_test_replaced"] is replaced
    assert plugin.nexus_test_own is True
    assert held.tier == "served"


def test_a_restore_of_a_candidate_that_changed_nothing_else_returns_nothing(tmp_path):
    scheduler = _scheduler([])
    forward, digest = _stage_identity_forward(tmp_path)

    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert restored["forward"]["boot_state_returned"] == []


class Backend:
    """An attention backend a submodule holds as a plain attribute, as
    SGLang's layers hold ``attn_backend``."""

    def plan(self):
        return "stock"


def _held_candidate(root, model, source):
    scheduler = _scheduler([])
    scheduler.tp_worker.model_runner.model = model
    (root / "candidates").mkdir()
    (root / "candidates" / "held.py").write_text(source)
    _reload(
        scheduler,
        root,
        job="candidate-b1",
        forward="candidates/held.py",
        forward_sha256=hashlib.sha256(source.encode()).hexdigest(),
    )
    return scheduler


def test_a_restore_returns_what_the_candidate_changed_inside_held_objects(tmp_path):
    """#247 (b): a candidate appends to a list a submodule holds, changes a
    nested dict, adds to and removes from a set, and changes a dict inside a
    tuple. The restore puts each back in place and names it."""
    model = Layered()
    attention = model.self_attn
    attention.streams = streams = ["stream-1"]
    attention.config = {"layers": {"0": "stock"}}
    attention.seen = {"stock", "warm"}
    attention.pair = ({"tier": "stock"}, "fixed")
    scheduler = _held_candidate(
        tmp_path,
        model,
        """\
def forward(self, *args, **kwargs):
    self.self_attn.streams.append("stream-2")
    self.self_attn.config["layers"]["0"] = "tuned"
    self.self_attn.seen.add("tuned")
    self.self_attn.seen.discard("warm")
    self.self_attn.pair[0]["tier"] = "tuned"
    return type(self).forward(self, *args, **kwargs)
""",
    )
    model.forward(1, 2, 3)

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert attention.streams is streams and streams == ["stream-1"]
    assert attention.config == {"layers": {"0": "stock"}}
    assert attention.seen == {"stock", "warm"}
    assert attention.pair == ({"tier": "stock"}, "fixed")
    assert {
        "model.self_attn.streams.1",
        "model.self_attn.config.layers.0",
        "model.self_attn.seen.'tuned'",
        "model.self_attn.seen.'warm'",
        "model.self_attn.pair.0.tier",
    } <= set(restored["forward"]["boot_state_returned"])


def test_a_restore_walks_a_held_container_that_holds_itself(tmp_path):
    """#259 re-review P14: a container the model holds can reach itself (a
    graph of layers, a parent link). The walk copies it once and stops, and
    the restore still puts back what the candidate changed in it."""
    model = Layered()
    model.self_attn.graph = graph = {"tier": "stock"}
    graph["self"] = graph
    scheduler = _held_candidate(
        tmp_path,
        model,
        """\
def forward(self, *args, **kwargs):
    self.self_attn.graph["tier"] = "tuned"
    return type(self).forward(self, *args, **kwargs)
""",
    )
    assert [entry[2] for entry in forward_module._BOOT_STATES[model]].count(graph) == 1
    model.forward(1, 2, 3)

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert graph["tier"] == "stock" and graph["self"] is graph
    assert "model.self_attn.graph.tier" in (restored["forward"]["boot_state_returned"])


def test_a_restore_returns_classes_reached_through_plain_attributes(
    tmp_path, monkeypatch
):
    """#247 (c): a candidate patches the class of a backend a submodule
    holds as a plain attribute. It is not on a submodule's MRO; the restore
    puts it back."""
    monkeypatch.setattr(Backend, "plan", Backend.plan)
    model = Layered()
    model.self_attn.backend = Backend()
    scheduler = _held_candidate(
        tmp_path,
        model,
        """\
def forward(self, *args, **kwargs):
    type(self.self_attn.backend).plan = lambda backend: "tuned"
    type(self.self_attn.backend).fused = property(lambda backend: True)
    return type(self).forward(self, *args, **kwargs)
""",
    )
    model.forward(1, 2, 3)

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert model.self_attn.backend.plan() == "stock"
    assert not hasattr(Backend, "fused")
    assert {f"{__name__}.Backend.plan", f"{__name__}.Backend.fused"} <= set(
        restored["forward"]["boot_state_returned"]
    )


def test_a_restore_leaves_data_the_engine_set_on_a_reached_class(tmp_path):
    """#259 re-review N-F1: a layer holds a hook handle, so its class is
    reached; while the candidate serves, the engine registers a hook
    elsewhere and counts the class's ``next_id`` up, as torch's
    ``RemovableHandle`` does. Putting the counter back would give the next
    hook a used id and drop a hook, so data on a reached class is kept and
    named; only code there is put back."""

    class Handle:
        next_id = 0

        def __init__(self):
            self.id = Handle.next_id
            Handle.next_id += 1

    model = Layered()
    model.self_attn.handle = Handle()
    scheduler = _held_candidate(
        tmp_path,
        model,
        """\
def forward(self, *args, **kwargs):
    return type(self).forward(self, *args, **kwargs)
""",
    )
    engine_hook = Handle()

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert Handle().id == engine_hook.id + 1
    assert restored["forward"]["boot_state_returned"] == []
    assert (
        f"{__name__}.{Handle.__qualname__}.next_id"
        in (restored["forward"]["boot_state_kept"])
    )


def test_a_restore_leaves_what_the_engine_changed_inside_module_state(
    tmp_path, monkeypatch
):
    """#259 review F1: while a candidate serves, the engine's runtime counts
    hook ids on a class a module holds an instance of
    (``RemovableHandle.next_id``) and prepends to module-held lists
    (``sys.path`` for aiter's JIT dir, ``warnings.filters``). What a module
    holds is copied one level deep, so the restore leaves these; a change a
    candidate makes there is left to the stock-null measurement (#247)."""

    class Handle:
        next_id = 0

    library = ModuleType("nexus_test_engine_runtime")
    library.handle = Handle()
    library.paths = paths = ["site"]
    library.cache = {"stock.csv": {"block_m": 32}}
    monkeypatch.setitem(sys.modules, library.__name__, library)
    scheduler = _scheduler([])
    forward, digest = _stage_identity_forward(tmp_path)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    Handle.next_id += 1
    paths.insert(0, "jit")
    library.cache["stock.csv"]["block_m"] = 64

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert Handle.next_id == 1
    assert library.paths is paths and paths == ["jit", "site"]
    assert library.cache == {"stock.csv": {"block_m": 64}}
    assert restored["forward"]["boot_state_returned"] == []


def test_a_restore_leaves_the_adapters_own_classes(tmp_path, monkeypatch):
    """The control plugin's classes are not the candidate's: one held by the
    model is not copied, so a method its class gains while the candidate
    serves stays (code, which a reached class's restore puts back; #259
    re-review P5)."""
    model = Layered()
    model.self_attn.refused = errors.Refused("held")
    scheduler = _held_candidate(
        tmp_path,
        model,
        """\
def forward(self, *args, **kwargs):
    return type(self).forward(self, *args, **kwargs)
""",
    )
    monkeypatch.setattr(
        errors.Refused, "nexus_test_own", lambda refused: True, raising=False
    )

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert errors.Refused("held").nexus_test_own() is True
    assert restored["forward"]["boot_state_returned"] == []


def test_a_held_key_that_cannot_be_named_does_not_fail_the_swap(tmp_path):
    """#259 review F2: the walk keeps keys as they are and names only what
    differs, so a key whose ``__str__`` fails, or is slow (a tensor), costs
    the swap nothing; one the candidate added is put back under a stand-in
    name (#259 re-review). A held dict's own ``items()`` and a held list's own ``__iter__``
    are not called (#259 re-review P17, P28)."""

    class Unnamed:
        def __str__(self):
            raise RuntimeError("no name")

        __repr__ = __str__

    class Guarded(dict):
        def items(self):
            raise RuntimeError("engine-only view")

    class GuardedList(list):
        def __iter__(self):
            raise RuntimeError("engine-only view")

    model = Layered()
    model.self_attn.by_key = {Unnamed(): "stock"}
    model.self_attn.members = members = {Unnamed()}
    model.self_attn.guarded = Guarded(tier="stock")
    model.self_attn.guarded_list = GuardedList(["stock"])
    scheduler = _held_candidate(
        tmp_path,
        model,
        """\
def forward(self, *args, **kwargs):
    return type(self).forward(self, *args, **kwargs)
""",
    )
    added = Unnamed()
    members.add(added)

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert added not in members and len(members) == 1
    assert restored["forward"]["boot_state_returned"] == [
        "model.self_attn.members.<unnamed Unnamed>"
    ]


def test_a_restore_leaves_the_root_forward_to_the_swap(tmp_path):
    """#246 review P9: the root model's ``forward`` and baseline attribute
    are the swap's to put back, so the boot state skips them and the
    restore does not name them; any other root attribute the candidate set
    is returned."""
    scheduler = _scheduler([])
    model = scheduler.tp_worker.model_runner.model = Layered()
    source = (
        "def forward(self, *args, **kwargs):\n"
        "    self.tuned = True\n"
        "    type(self).nexus_test_tuned = True\n"
        "    return type(self).forward(self, *args, **kwargs)\n"
    )
    (tmp_path / "candidates").mkdir()
    (tmp_path / "candidates" / "root.py").write_text(source)
    digest = hashlib.sha256(source.encode()).hexdigest()
    _reload(
        scheduler,
        tmp_path,
        job="candidate-b1",
        forward="candidates/root.py",
        forward_sha256=digest,
    )
    model.forward(1, 2, 3)
    candidate = model.forward

    # Putting the boot state back, in whatever order, leaves the swap's
    # names: the candidate still serves until the swap is undone.
    assert "model.tuned" in forward_module._return_to(
        forward_module._BOOT_STATES[model]
    )
    assert model.forward == candidate
    assert hasattr(model, constants.BASELINE_FORWARD_ATTR)
    model.forward(1, 2, 3)

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert "forward" not in vars(model)
    assert not hasattr(model, constants.BASELINE_FORWARD_ATTR)
    assert "tuned" not in vars(model)
    assert not hasattr(Layered, "nexus_test_tuned")
    returned = restored["forward"]["boot_state_returned"]
    assert {"model.tuned", f"{__name__}.Layered.nexus_test_tuned"} <= set(returned)
    assert not {"model.forward", f"model.{constants.BASELINE_FORWARD_ATTR}"} & set(
        returned
    )


def test_a_swap_that_a_rank_fails_leaves_no_boot_state(tmp_path):
    """#246 review P11: a swap undone because a rank failed it drops the
    boot state it stored, so the model has none to restore to and a later
    swap stores its own."""
    scheduler = _scheduler([])
    model = scheduler.tp_worker.model_runner.model
    forward, digest = _stage_identity_forward(tmp_path)

    def gather(value):
        failed = "no memory" if value.get("stage") == "swap" else None
        return [value, dict(value, rank=1, error=failed)]

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
            gather=gather,
        )

    assert model not in forward_module._BOOT_STATES
    _reload(
        scheduler, tmp_path, job="candidate-b2", forward=forward, forward_sha256=digest
    )
    assert model in forward_module._BOOT_STATES


def test_a_restore_after_a_mixed_stage_swap_returns_every_stage_to_boot(tmp_path):
    """Under pp>1 stage 0 can commit before stage 1 refuses and undoes. A
    restore then puts stage 0 back and finds stage 1 already there; each
    stage gathers only among its own ranks, so the two paths never meet."""
    forward, digest = _stage_identity_forward(tmp_path)
    committed, refused = _scheduler([]), _scheduler([])

    _reload(committed, tmp_path, job="b1", forward=forward, forward_sha256=digest)

    def stage_1_refuses(value):
        failed = "layout" if value.get("stage") == "swap" else None
        return [value, dict(value, rank=1, error=failed)]

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            refused,
            tmp_path,
            job="b1",
            forward=forward,
            forward_sha256=digest,
            gather=stage_1_refuses,
        )

    def no_gather(value):
        raise AssertionError("a stage already on its baseline gathers nothing")

    put_back = _reload(committed, tmp_path, job="restore", restore=True)
    already = _reload(refused, tmp_path, job="restore", restore=True, gather=no_gather)

    assert put_back["status"] == "reloaded" and put_back["forward"]["restored"]
    assert already["status"] == "reloaded" and already["baseline"] is True
    for scheduler in (committed, refused):
        model = scheduler.tp_worker.model_runner.model
        assert "forward" not in vars(model)
        assert not hasattr(model, constants.BASELINE_FORWARD_ATTR)


def test_a_boot_state_that_cannot_be_returned_fails_the_restore(tmp_path, monkeypatch):
    """When the boot state does not hold after it is put back, the restore
    fails and the engine is not reported as serving its baseline."""
    scheduler = _scheduler([])
    forward, digest = _stage_identity_forward(tmp_path)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    passes = iter([["model.x"], ["model.x"]])
    returned = lambda state, kept=None: next(passes, [])
    monkeypatch.setattr(forward_module, "_return_to", returned)
    monkeypatch.setattr(hot_reload_module, "_return_to", returned)

    with pytest.raises(RuntimeError, match="swap failed"):
        _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    record = json.loads((tmp_path / "restore-A0" / "a1" / "rank-0.json").read_text())
    assert "boot state was not restored" in record["ranks_failed"]["0"]


def test_a_candidate_that_fails_after_wrapping_a_library_leaves_nothing(
    tmp_path, monkeypatch
):
    library = ModuleType("nexus_test_fused_moe")
    library.get_2stage_cfgs = stock = lambda *args: ("stock",)
    monkeypatch.setitem(sys.modules, library.__name__, library)
    scheduler = _scheduler([])
    relative = "candidates/broken.py"
    (tmp_path / "candidates").mkdir()
    (tmp_path / relative).write_text(
        LEAKY_FORWARD.replace("\n\ndef forward", "\n\nraise ValueError\n\ndef forward")
    )
    digest = hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest()

    with pytest.raises(RuntimeError, match="swap failed"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=relative,
            forward_sha256=digest,
        )

    assert library.get_2stage_cfgs is stock


# A candidate's own teardown() (nexus-compiler#722, from
# sgl-project/sglang#53817's review): the restore's walk starts from the
# model, so it misses a change inside an object the model never reaches.


class Scheduler:
    """SGLang's scheduler class, which the served model never reaches."""

    def run_batch(self):
        return "stock"


#: sgl-project/sglang#53817 review (comment 7418550145): "a candidate that
#: wrapped ``Scheduler.run_batch`` at import kept counting after restore
#: (6 → 18 calls)".
WRAPS_RUN_BATCH = """\
import sys

library = sys.modules["nexus_test_scheduler"]
stock_run_batch = library.Scheduler.run_batch


def counted(self, *args, **kwargs):
    library.calls.append(1)
    return stock_run_batch(self, *args, **kwargs)


library.Scheduler.run_batch = counted


def forward(self, *args, **kwargs):
    library.served = self
    self.self_attn.bound = True
    return type(self).forward(self, *args, **kwargs)
"""


#: It notes whether what the restore's walk takes away is still there.
TEARDOWN = """

def teardown():
    served = library.served
    library.seen.append(served and vars(served.self_attn).get("bound"))
    library.Scheduler.run_batch = stock_run_batch
"""


RAISING_TEARDOWN = """

def teardown():
    raise ValueError("half undone")
"""


def _wrapping(root, monkeypatch, teardown=""):
    """A served Layered model, the scheduler's module, and the candidate
    that wraps its run_batch, staged with ``teardown``."""
    library = ModuleType("nexus_test_scheduler")
    library.Scheduler, library.calls, library.seen = Scheduler, [], []
    library.served = None
    monkeypatch.setitem(sys.modules, library.__name__, library)
    monkeypatch.setattr(Scheduler, "run_batch", Scheduler.run_batch)
    scheduler = _scheduler([])
    scheduler.tp_worker.model_runner.model = Layered()
    source = WRAPS_RUN_BATCH + teardown
    relative = "candidates/wraps_run_batch.py"
    (root / "candidates").mkdir(exist_ok=True)
    (root / relative).write_text(source)
    return library, scheduler, relative, hashlib.sha256(source.encode()).hexdigest()


def _peer_fails_the_swap(value):
    failed = "boot state was not restored" if value.get("stage") == "swap" else None
    return [value, dict(value, rank=1, error=failed)]


def _rank_record(root, job):
    return json.loads((root / job / "a1" / "rank-0.json").read_text())


def test_a_wrapper_the_walk_misses_outlives_a_restore_without_teardown(
    tmp_path, monkeypatch
):
    """The gap #53817's reviewers reproduced, on this adapter: the wrapper
    keeps counting after the restore, into every later job's window, the
    stock nulls' included."""
    library, scheduler, forward, digest = _wrapping(tmp_path, monkeypatch)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    for _ in range(6):
        Scheduler().run_batch()

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)
    for _ in range(12):
        Scheduler().run_batch()

    assert restored["status"] == "reloaded" and "teardown" not in restored
    assert len(library.calls) == 18


def test_a_restore_runs_the_candidates_teardown_before_its_walk(tmp_path, monkeypatch):
    """nexus-compiler#722: the restore runs the file's teardown() first, so
    the wrapper stops counting at the restore (6, not 18); the walk then
    returns what it reaches, as without one."""
    library, scheduler, forward, digest = _wrapping(tmp_path, monkeypatch, TEARDOWN)
    model = scheduler.tp_worker.model_runner.model
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    model.forward(1, 2, 3)
    for _ in range(6):
        Scheduler().run_batch()

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)
    for _ in range(12):
        Scheduler().run_batch()

    assert len(library.calls) == 6
    assert library.seen == [True]
    assert "bound" not in vars(model.self_attn)
    assert "model.self_attn.bound" in restored["forward"]["boot_state_returned"]
    assert restored["teardown"]["error"] is None
    assert "teardown_left" not in restored
    assert model not in forward_module._TEARDOWNS


def test_a_teardown_that_raises_leaves_neither_forward_serving(tmp_path, monkeypatch):
    """nexus-compiler#722: a teardown() that raises fails the restore on its
    rank before the walk, and the record's ``teardown_left`` has the route
    answer untrusted: the candidate, half undone, cannot serve either."""
    library, scheduler, forward, digest = _wrapping(
        tmp_path, monkeypatch, RAISING_TEARDOWN
    )
    model = scheduler.tp_worker.model_runner.model
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    record = _rank_record(tmp_path, "restore-A0")
    assert record["teardown"]["error"] == "ValueError('half undone')"
    assert record["teardown_left"] == "teardown() raised: ValueError('half undone')"
    assert "teardown() raised: ValueError: half undone" in record["ranks_failed"]["0"]
    assert "forward" in vars(model)


def test_a_restore_a_peer_fails_after_the_teardown_ran_is_left_untrusted(
    tmp_path, monkeypatch
):
    """nexus-compiler#722: once a rank's teardown() ran, the rank group's
    undo puts the candidate's forward back without what its teardown
    undid, so it cannot serve again either."""
    library, scheduler, forward, digest = _wrapping(tmp_path, monkeypatch, TEARDOWN)
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )
    scheduler.tp_worker.model_runner.model.forward(1, 2, 3)

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="restore-A0",
            restore=True,
            gather=_peer_fails_the_swap,
        )

    record = _rank_record(tmp_path, "restore-A0")
    assert record["teardown"]["error"] is None
    assert record["teardown_left"] == (
        "teardown() ran, so the candidate cannot serve again"
    )
    assert forward_module._forward_installed(scheduler)


def test_a_refused_candidate_tears_down_before_the_undo(tmp_path, monkeypatch):
    """nexus-compiler#722: a candidate whose file ran on this rank, refused
    by its rank group, tears down before the undo walks the boot state
    back: a 409, the previous forward serving and nothing left counting."""
    library, scheduler, forward, digest = _wrapping(tmp_path, monkeypatch, TEARDOWN)
    model = scheduler.tp_worker.model_runner.model

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
            gather=_peer_fails_the_swap,
        )
    Scheduler().run_batch()

    record = _rank_record(tmp_path, "candidate-b1")
    assert library.calls == [] and library.seen == [None]
    assert record["teardown"]["error"] is None and "teardown_left" not in record
    assert not forward_module._forward_swap_active(scheduler)
    assert model not in forward_module._TEARDOWNS


def test_a_refused_candidate_whose_teardown_raises_is_left_untrusted(
    tmp_path, monkeypatch
):
    library, scheduler, forward, digest = _wrapping(
        tmp_path, monkeypatch, RAISING_TEARDOWN
    )

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
            gather=_peer_fails_the_swap,
        )

    record = _rank_record(tmp_path, "candidate-b1")
    assert record["teardown_left"] == "teardown() raised: ValueError('half undone')"
    assert not forward_module._forward_swap_active(scheduler)


def test_a_teardown_that_is_not_callable_is_refused_before_it_serves(
    tmp_path, monkeypatch
):
    library, scheduler, forward, digest = _wrapping(
        tmp_path, monkeypatch, "\nteardown = True\n"
    )

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
        )

    record = _rank_record(tmp_path, "candidate-b1")
    assert "a forward file's teardown must be callable" in record["ranks_failed"]["0"]
    assert "teardown" not in record
    assert not forward_module._forward_swap_active(scheduler)


#: #49 review round 2: ways a file's own code refuses it, here after it
#: wrapped run_batch and defined its teardown().
OWN_CODE_FAILS = {
    "past its deadline": "\nimport time\n\ntime.sleep(30)\n",
    "raises": '\nraise ValueError("built half")\n',
    "defines no forward": "\nforward = None\n",
}


@pytest.mark.parametrize("fails", list(OWN_CODE_FAILS))
def test_a_candidate_its_own_code_refuses_still_tears_down(
    tmp_path, monkeypatch, fails
):
    """#49 review round 2: a file refused by its own code after it defined
    teardown() is a refused candidate whose file ran: its teardown runs
    before the undo, the previous forward serves and nothing is left
    counting."""
    monkeypatch.setattr(hot_reload_module, "LOAD_DEADLINE_S", 0.2)
    library, scheduler, forward, digest = _wrapping(
        tmp_path, monkeypatch, TEARDOWN + OWN_CODE_FAILS[fails]
    )

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
        )
    Scheduler().run_batch()

    record = _rank_record(tmp_path, "candidate-b1")
    assert library.calls == [] and library.seen == [None]
    assert record["teardown"]["error"] is None and "teardown_left" not in record
    assert not forward_module._forward_swap_active(scheduler)


def test_a_file_whose_code_fails_before_its_teardown_leaves_its_wrapper(
    tmp_path, monkeypatch
):
    """The adapter runs only a teardown() the file defined: a file whose
    own code raised before defining one leaves its wrapper, as a file
    without one does."""
    library, scheduler, forward, digest = _wrapping(
        tmp_path, monkeypatch, OWN_CODE_FAILS["raises"] + TEARDOWN
    )

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
        )
    Scheduler().run_batch()

    record = _rank_record(tmp_path, "candidate-b1")
    assert library.calls == [1] and library.seen == []
    assert "teardown" not in record and "teardown_left" not in record


def test_a_banked_forward_serves_from_the_boot_capture_and_its_restore_tears_down(
    tmp_path, monkeypatch
):
    """The final's boot (``BANKED_ENV``) runs the file and serves its forward
    from the boot capture. A restore of that boot runs the file's
    teardown() first, as any restore does (#49 review F1)."""
    library, scheduler, _, _ = _wrapping(tmp_path, monkeypatch, TEARDOWN)
    path = tmp_path / "banked.py"
    path.write_text(WRAPS_RUN_BATCH + TEARDOWN)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(
        sys.modules, "torch.distributed", SimpleNamespace(is_initialized=lambda: False)
    )
    monkeypatch.setenv(
        constants.BANKED_ENV,
        json.dumps(
            {"path": str(path), "sha256": digest, "record_dir": str(tmp_path / "rec")}
        ),
    )
    model = scheduler.tp_worker.model_runner.model

    served = forward_module._around_init_all_cuda_graphs(
        lambda scheduler: model.forward(1, 2, 3), scheduler
    )

    record = json.loads((tmp_path / "rec" / "rank-0.json").read_text())
    assert served == ("stock", 1)
    assert record == {"sha256": digest, "rank": 0, "active": True, "capture_calls": 1}
    assert library.seen == [] and model in forward_module._TEARDOWNS

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)
    Scheduler().run_batch()

    assert restored["status"] == "reloaded" and restored["forward"]["restored"]
    assert restored["teardown"]["error"] is None and library.seen == [True]
    assert library.calls == []
    assert "forward" not in vars(model) and model not in forward_module._TEARDOWNS


# Process state the boot state misses (sgl-project/sglang#53817's
# ProcessStateGuard and parameter-layout check).


class Weight:
    """A parameter as ``named_parameters`` yields it; ``ptr`` is its
    storage, which a plain object holds out of reach of the boot state."""

    def __init__(self, ptr):
        self.ptr, self.shape, self.dtype = ptr, (4, 4), "torch.bfloat16"

    def data_ptr(self):
        return self.ptr

    def stride(self):
        return (4, 1)


WEIGHT = Weight(0x1000)


class Weighted(Model):
    def named_parameters(self):
        return [("lm_head.weight", WEIGHT)]


def _candidate(root, source):
    relative = "candidates/state.py"
    (root / "candidates").mkdir(exist_ok=True)
    (root / relative).write_text(
        source + "\n\ndef forward(self, *a, **k):\n"
        "    return type(self).forward(self, *a, **k)\n"
    )
    return relative, hashlib.sha256((root / relative).read_bytes()).hexdigest()


def _weighted_scheduler(monkeypatch):
    monkeypatch.setattr(WEIGHT, "ptr", 0x1000)
    scheduler = _scheduler([])
    scheduler.tp_worker.model_runner.model = Weighted()
    return scheduler


def test_a_restore_that_leaves_a_torch_flag_moved_fails(tmp_path, monkeypatch):
    scheduler = _weighted_scheduler(monkeypatch)
    forward, digest = _candidate(
        tmp_path, "import torch\ntorch.set_float32_matmul_precision('medium')"
    )
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )

    with pytest.raises(RuntimeError, match="swap failed"):
        _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    record = json.loads((tmp_path / "restore-A0" / "a1" / "rank-0.json").read_text())
    assert (
        "torch float32_matmul_precision: 'highest' -> 'medium'"
        in record["ranks_failed"]["0"]
    )
    # The rank group's undo put the candidate back, and with it the
    # reference, so a later restore is checked against the boot again.
    assert forward_module._forward_installed(scheduler)
    sys.modules["torch"].set_float32_matmul_precision("highest")
    _reload(scheduler, tmp_path, job="restore-A1", restore=True)
    assert not forward_module._forward_swap_active(scheduler)


def test_a_load_that_moves_a_parameter_fails_and_names_what_it_left(
    tmp_path, monkeypatch
):
    scheduler = _weighted_scheduler(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "nexus_test_weights", SimpleNamespace(weight=WEIGHT)
    )
    forward, digest = _candidate(
        tmp_path,
        "import sys, torch\n"
        "torch.set_float32_matmul_precision('medium')\n"
        "sys.modules['nexus_test_weights'].weight.ptr = 0x2000",
    )

    with pytest.raises(RuntimeError, match="swap failed"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
        )

    record = json.loads((tmp_path / "candidate-b1" / "a1" / "rank-0.json").read_text())
    assert "parameter layout: 1 moved (lm_head.weight)" in (record["ranks_failed"]["0"])
    # The undo put the forward back but neither of these; the route reads
    # this and answers untrusted rather than 409.
    assert record["process_state_left"] == [
        "torch float32_matmul_precision: 'highest' -> 'medium'",
        "parameter layout: 1 moved (lm_head.weight)",
    ]
    assert not forward_module._forward_swap_active(scheduler)
    sys.modules["torch"].set_float32_matmul_precision("highest")


def test_a_recapture_that_moves_a_parameter_stops_the_engine(tmp_path, monkeypatch):
    """No rollback puts a parameter back: capturing the previous forward
    finds it moved too (nexus-compiler#722), so the engine stops."""
    scheduler = _weighted_scheduler(monkeypatch)
    forward, digest = _stage_identity_forward(tmp_path)
    recapture = hot_reload_module._recapture_engine

    def moving(*args, **kwargs):
        WEIGHT.ptr = 0x3000
        return recapture(*args, **kwargs)

    monkeypatch.setattr(hot_reload_module, "_recapture_engine", moving)

    with pytest.raises(RuntimeError, match="recapture and its rollback failed"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
        )

    record = json.loads((tmp_path / "candidate-b1" / "a1" / "rank-0.json").read_text())
    assert record["status"] == "recapture and its rollback failed; engine stopped"
    assert "lm_head.weight" in record["reason"]
    assert record["process_state_left"] == [
        "parameter layout: 1 moved (lm_head.weight)"
    ]


def test_a_restore_keeps_and_names_environment_and_path_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXUS_TEST_ENV", "boot")
    monkeypatch.syspath_prepend(str(tmp_path))
    scheduler = _weighted_scheduler(monkeypatch)
    forward, digest = _candidate(
        tmp_path,
        "import os, sys\nos.environ['NEXUS_TEST_ENV'] = 'tuned'\n"
        "sys.path.append('/nexus-test')",
    )
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    # The engine's runtime changes both while a candidate serves; the
    # adapter's own NEXUS_COMPILER_ACTIVE_JOB is not named.
    assert restored["status"] == "reloaded"
    assert restored["forward"]["process_state_kept"] == [
        "sys.path",
        "os.environ.NEXUS_TEST_ENV",
    ]


def test_a_load_over_a_candidate_that_left_state_fails_its_undo(tmp_path, monkeypatch):
    """A load replaces an installed candidate, so its undo runs the
    restore's process-state check first: one whose file left torch state
    moved fails the undo stage, the candidate is reinstated with its
    reference, and its restore is still checked against the boot."""
    scheduler = _weighted_scheduler(monkeypatch)
    forward, digest = _candidate(
        tmp_path, "import torch\ntorch.set_float32_matmul_precision('medium')"
    )
    _reload(
        scheduler, tmp_path, job="candidate-b1", forward=forward, forward_sha256=digest
    )

    with pytest.raises(RuntimeError, match="undo failed"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b2",
            forward=forward,
            forward_sha256=digest,
        )

    record = json.loads((tmp_path / "candidate-b2" / "a1" / "rank-0.json").read_text())
    assert (
        "torch float32_matmul_precision: 'highest' -> 'medium'"
        in record["ranks_failed"]["0"]
    )
    assert forward_module._forward_installed(scheduler)

    # The refused replacement's undo put back the first candidate's
    # reference, so its restore is still checked against the boot.
    with pytest.raises(RuntimeError, match="swap failed"):
        _reload(scheduler, tmp_path, job="restore-A0", restore=True)
    record = json.loads((tmp_path / "restore-A0" / "a1" / "rank-0.json").read_text())
    assert (
        "torch float32_matmul_precision: 'highest' -> 'medium'"
        in record["ranks_failed"]["0"]
    )


def test_a_replacement_writes_its_undo_group_before_the_next_file_runs(
    tmp_path, monkeypatch
):
    scheduler = _weighted_scheduler(monkeypatch)
    first, first_digest = _named_forward(tmp_path, "first", _serves("first"))
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )
    record_path = tmp_path / "candidate-b1" / "a1" / "rank-0.json"
    second_source = (
        "import json\n"
        "from pathlib import Path\n"
        f"record = json.loads(Path({str(record_path)!r}).read_text())\n"
        "assert [entry['stage'] for entry in record['undo_group']] == ['undo']\n"
        "assert record['replaced']['restored'] is True\n" + _serves("second")
    )
    second, second_digest = _named_forward(tmp_path, "second", second_source)

    record = _reload(
        scheduler,
        tmp_path,
        job="candidate-b1",
        forward=second,
        forward_sha256=second_digest,
    )

    assert record["status"] == "reloaded"


def test_a_replacement_whose_undo_gather_dies_keeps_the_old_candidate_and_says_undo(
    tmp_path, monkeypatch
):
    scheduler = _weighted_scheduler(monkeypatch)
    model = scheduler.tp_worker.model_runner.model
    first, first_digest = _named_forward(tmp_path, "first", _serves("first"))
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )
    second, second_digest = _named_forward(tmp_path, "second", _serves("second"))

    def dying(status):
        if status["stage"] == "undo":
            raise RuntimeError("the group's gather timed out")
        return _lockstep(0)(status)

    with pytest.raises(RuntimeError, match="gather timed out"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=second,
            forward_sha256=second_digest,
            gather=dying,
        )

    record = _rank_record(tmp_path, "candidate-b1")
    assert record["status"] == "undo failed"
    assert "gather timed out" in record["ranks_failed"]["0"]
    assert forward_module._forward_installed(scheduler)
    assert model.forward(1, 2, 3) == "first"


def test_a_load_that_leaves_parameters_unreadable_names_it_left(tmp_path, monkeypatch):
    scheduler = _weighted_scheduler(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "nexus_test_weights", SimpleNamespace(weight=WEIGHT)
    )
    monkeypatch.setattr(WEIGHT, "data_ptr", WEIGHT.data_ptr)
    forward, digest = _candidate(
        tmp_path,
        "import sys\nsys.modules['nexus_test_weights'].weight.data_ptr = lambda: 1 / 0",
    )

    with pytest.raises(RuntimeError, match="swap failed"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=forward,
            forward_sha256=digest,
        )

    record = json.loads((tmp_path / "candidate-b1" / "a1" / "rank-0.json").read_text())
    assert record["process_state_left"] == [
        "unreadable: ZeroDivisionError('division by zero')"
    ]


# Replacing an installed candidate in one request (sonle5/nexus-compiler#722).


def _named_forward(root, name, source):
    relative = f"candidates/{name}.py"
    (root / "candidates").mkdir(exist_ok=True)
    (root / relative).write_text(source)
    return relative, hashlib.sha256((root / relative).read_bytes()).hexdigest()


def _serves(name):
    return f"def forward(self, *args, **kwargs):\n    return {name!r}\n"


def _peer_fails_once(stage, error="RuntimeError('peer boom')"):
    """A gather in which rank 1 reports ``error`` at ``stage`` once."""
    failed = []

    def gather(value):
        peer = dict(value, rank=1)
        key = (
            "recapture"
            if value.get("schema_version") == constants.RECAPTURE_SCHEMA
            else value.get("stage")
        )
        if key == stage and not failed:
            failed.append(key)
            peer["error"] = error
            if key == "recapture":
                peer["recaptured"] = []
        return [value, peer]

    return gather


def test_a_second_load_replaces_the_installed_candidate_in_one_request(tmp_path):
    calls = []
    scheduler = _scheduler(calls)
    model = scheduler.tp_worker.model_runner.model
    first, first_digest = _named_forward(tmp_path, "first", _serves("first"))
    second, second_digest = _named_forward(tmp_path, "second", _serves("second"))
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )
    assert model.forward(1, 2, 3) == "first"
    assert calls.count("recapture_decode") == 1

    record = _reload(
        scheduler,
        tmp_path,
        job="candidate-b1",
        gather=_lockstep(1),
        forward=second,
        forward_sha256=second_digest,
    )

    assert record["status"] == "reloaded"
    assert record["replaced"]["restored"] is True
    assert (
        record["replaced"]["baseline_forward_attr"] == constants.BASELINE_FORWARD_ATTR
    )
    assert record["forward"] == {
        "path": second,
        "sha256": second_digest,
        "installed": True,
    }
    assert [status["stage"] for status in record["undo_group"]] == ["undo", "undo"]
    assert [status["replaced"] for status in record["undo_group"]] == [True, True]
    status = record["recapture_group"][0]
    assert (
        status["graphs_after"]["target_decode"]
        != status["graphs_before"]["target_decode"]
    )
    assert model.forward(1, 2, 3) == "second"
    # One recapture for the replacement: the undo is the restore's walk, and
    # only the new candidate's graphs were captured.
    assert calls.count("recapture_decode") == 2

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert restored["status"] == "reloaded"
    assert restored["forward"]["restored"] is True
    assert model.forward(1, 2, 3) == ("stock", 1)
    assert calls.count("recapture_decode") == 3
    assert "forward" not in vars(model)
    assert not forward_module._forward_swap_active(scheduler)


def test_a_stock_forward_load_replaces_an_installed_candidate(tmp_path):
    """The stock null loads over an installed candidate: the class forward
    is read while the adapter's own baseline is installed."""
    calls = []
    scheduler = _scheduler(calls)
    model = scheduler.tp_worker.model_runner.model
    first, first_digest = _named_forward(tmp_path, "first", _serves("first"))
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )

    record = _reload(scheduler, tmp_path, job="null-1", stock_forward=True)

    assert record["status"] == "reloaded"
    assert record["replaced"]["restored"] is True
    assert record["forward"]["path"].endswith("Model.forward")
    assert record["forward"]["installed"] is True
    assert model.forward.__func__ is not Model.forward
    assert model.forward.__func__.__code__ is Model.forward.__code__
    assert model.forward(1, 2, 3) == ("stock", 1)
    assert calls.count("recapture_decode") == 2
    _reload(scheduler, tmp_path, job="restore-null-1", restore=True)
    assert "forward" not in vars(model)


def test_a_replacement_runs_the_old_candidates_teardown_before_the_new_one_loads(
    tmp_path, monkeypatch
):
    library, scheduler, forward, digest = _wrapping(tmp_path, monkeypatch, TEARDOWN)
    model = scheduler.tp_worker.model_runner.model
    _reload(
        scheduler,
        tmp_path,
        job="candidate-b1",
        forward=forward,
        forward_sha256=digest,
    )
    model.forward(1, 2, 3)
    for _ in range(6):
        Scheduler().run_batch()

    second_source = (
        "import sys\n"
        "library = sys.modules['nexus_test_scheduler']\n"
        "\n"
        "\n"
        "def forward(self, *args, **kwargs):\n"
        "    library.second = self\n"
        "    return 'second'\n"
        "\n"
        "\n"
        "def teardown():\n"
        "    library.seen.append('second')\n"
    )
    second, second_digest = _named_forward(tmp_path, "second", second_source)

    record = _reload(
        scheduler,
        tmp_path,
        job="candidate-b2",
        forward=second,
        forward_sha256=second_digest,
    )
    for _ in range(12):
        Scheduler().run_batch()

    assert record["status"] == "reloaded"
    assert record["replaced"]["teardown"]["error"] is None
    assert record["replaced"]["restored"] is True
    assert library.seen == [True]
    assert len(library.calls) == 6
    assert model.forward(1, 2, 3) == "second"
    assert "bound" not in vars(model.self_attn)

    restored = _reload(scheduler, tmp_path, job="restore-A0", restore=True)

    assert restored["status"] == "reloaded"
    assert restored["teardown"]["error"] is None
    assert library.seen == [True, "second"]
    assert model.forward(1, 2, 3) == ("stock", 1)
    assert not forward_module._forward_swap_active(scheduler)


def test_a_replacement_whose_old_teardown_raises_is_refused_and_untrusted(
    tmp_path, monkeypatch
):
    library, scheduler, forward, digest = _wrapping(
        tmp_path, monkeypatch, RAISING_TEARDOWN
    )
    model = scheduler.tp_worker.model_runner.model
    runner = scheduler.tp_worker.model_runner
    _reload(
        scheduler,
        tmp_path,
        job="candidate-b1",
        forward=forward,
        forward_sha256=digest,
    )
    second, second_digest = _named_forward(tmp_path, "second", _serves("second"))

    with pytest.raises(RuntimeError, match="undo failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b2",
            forward=second,
            forward_sha256=second_digest,
        )

    record = _rank_record(tmp_path, "candidate-b2")
    assert record["status"] == "undo failed"
    assert record["replaced"]["teardown"]["error"] == "ValueError('half undone')"
    assert record["teardown_left"] == "teardown() raised: ValueError('half undone')"
    assert "teardown() raised: ValueError: half undone" in record["ranks_failed"]["0"]
    # The new file never loaded; the old candidate's forward still serves.
    assert "load" not in record and "rollback" not in record
    assert runner.calls.count("recapture_decode") == 1
    assert forward_module._forward_installed(scheduler)
    assert model.forward(1, 2, 3) == ("stock", 1)


def test_a_replacement_a_peer_fails_after_the_old_teardown_ran_is_untrusted(
    tmp_path, monkeypatch
):
    library, scheduler, forward, digest = _wrapping(tmp_path, monkeypatch, TEARDOWN)
    model = scheduler.tp_worker.model_runner.model
    runner = scheduler.tp_worker.model_runner
    _reload(
        scheduler,
        tmp_path,
        job="candidate-b1",
        forward=forward,
        forward_sha256=digest,
    )
    model.forward(1, 2, 3)
    second, second_digest = _named_forward(tmp_path, "second", _serves("second"))

    with pytest.raises(RuntimeError, match="undo failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b2",
            forward=second,
            forward_sha256=second_digest,
            gather=_peer_fails_once("undo"),
        )

    record = _rank_record(tmp_path, "candidate-b2")
    assert record["status"] == "undo failed"
    assert list(record["ranks_failed"]) == ["1"]
    assert library.seen == [True]
    assert record["replaced"]["teardown"]["error"] is None
    assert record["teardown_left"] == (
        "teardown() ran, so the candidate cannot serve again"
    )
    assert "load" not in record and "rollback" not in record
    assert runner.calls.count("recapture_decode") == 1
    assert forward_module._forward_installed(scheduler)


REPLACEMENT_FAILURE = {
    "prepare": "prepare failed on ranks",
    "undo": "undo failed on ranks",
    "swap": "swap failed on ranks",
    "recapture": "recapture failed on the rank group",
}


@pytest.mark.parametrize("stage", list(REPLACEMENT_FAILURE))
@pytest.mark.parametrize("who", ["this rank", "peer", "every rank"])
def test_a_replacement_that_fails_at_any_stage_keeps_one_forward(
    tmp_path, monkeypatch, stage, who
):
    """Every stage of a replacement agrees over the rank group. A failure
    before the undo leaves the old candidate serving; a failure after it
    (swap or recapture) returns to the boot forward and captures its graphs
    again on every rank, so the new file never serves the old candidate's
    graphs."""
    local = who != "peer"
    scheduler = (
        _weighted_scheduler(monkeypatch)
        if stage == "undo" and local
        else _scheduler([])
    )
    runner = scheduler.tp_worker.model_runner
    model = runner.model
    first_source = _serves("first")
    if stage == "undo" and local:
        first_source = (
            "import torch\ntorch.set_float32_matmul_precision('medium')\n"
            + first_source
        )
    first, first_digest = _named_forward(tmp_path, "first", first_source)
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )
    assert runner.calls.count("recapture_decode") == 1
    first_graph = runner.decode_cuda_graph_runner
    second_source = _serves("second")
    if stage == "swap" and local:
        second_source = "raise RuntimeError('built half')\n"
    second, second_digest = _named_forward(tmp_path, "second", second_source)
    if stage == "prepare" and local:
        second_digest = "0" * 64
    if stage == "recapture" and local:
        _fails_once(runner)
    gather = (
        _lockstep(1)
        if who == "every rank"
        else None
        if local
        else _peer_fails_once(stage)
    )

    with pytest.raises(RuntimeError, match=REPLACEMENT_FAILURE[stage]):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=second,
            forward_sha256=second_digest,
            gather=gather,
        )

    record = _rank_record(tmp_path, "candidate-b1")
    if stage == "prepare":
        assert record["status"] == "prepare failed"
        assert "replaced" not in record
        assert "load" not in record and "rollback" not in record
        assert runner.calls.count("recapture_decode") == 1
        assert forward_module._forward_installed(scheduler)
        assert model.forward(1, 2, 3) == "first"
    elif stage == "undo":
        assert record["status"] == "undo failed"
        assert "load" not in record and "rollback" not in record
        assert runner.calls.count("recapture_decode") == 1
        assert forward_module._forward_installed(scheduler)
        assert model.forward(1, 2, 3) == "first"
    elif stage == "swap":
        assert record["status"] == "swap failed; rolled back"
        assert record["replaced"]["restored"] is True
        assert record["rollback"]["recaptured"] == ["target_decode"]
        status = record["rollback"]["recapture_group"][0]
        assert (
            status["graphs_after"]["target_decode"]
            != status["graphs_before"]["target_decode"]
        )
        assert runner.decode_cuda_graph_runner is not first_graph
        assert record["forward"]["installed"] is False
        assert runner.calls.count("recapture_decode") == 2
        assert not forward_module._forward_swap_active(scheduler)
        assert model.forward(1, 2, 3) == ("stock", 1)
    else:
        assert record["status"] == "recapture failed; rolled back"
        assert record["replaced"]["restored"] is True
        assert record["rollback"]["recaptured"] == ["target_decode"]
        status = record["rollback"]["recapture_group"][0]
        assert status["graphs_after"]["target_decode"] is not None
        assert runner.decode_cuda_graph_runner is not first_graph
        assert record["forward"]["installed"] is False
        # A local capture that failed raised before capturing; its rollback
        # and a peer's rollback of this rank captured once each.
        assert runner.calls.count("recapture_decode") == (3 if not local else 2)
        assert not forward_module._forward_swap_active(scheduler)
        assert model.forward(1, 2, 3) == ("stock", 1)


def test_a_new_candidate_that_moves_a_parameter_during_a_replacement_stops_the_engine(
    tmp_path, monkeypatch
):
    """The rollback's recapture checks the layout against the boot
    reference, which the new file moved: the engine stops rather than
    serve the previous candidate's graphs."""
    scheduler = _weighted_scheduler(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "nexus_test_weights", SimpleNamespace(weight=WEIGHT)
    )
    first, first_digest = _named_forward(tmp_path, "first", _serves("first"))
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )
    moved = (
        "import sys\n"
        "sys.modules['nexus_test_weights'].weight.ptr = 0x2000\n" + _serves("second")
    )
    second, second_digest = _named_forward(tmp_path, "second", moved)

    with pytest.raises(RuntimeError, match="rollback failed"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=second,
            forward_sha256=second_digest,
        )

    record = _rank_record(tmp_path, "candidate-b1")
    assert record["status"] == "swap failed and its rollback failed; engine stopped"
    assert "lm_head.weight" in record["reason"]
    assert record["process_state_left"] == [
        "parameter layout: 1 moved (lm_head.weight)"
    ]
    assert record["forward"]["installed"] is False


def test_a_replacement_of_a_candidate_that_moved_a_parameter_fails_its_undo(
    tmp_path, monkeypatch
):
    """A candidate that moves a parameter while it serves fails the
    replacement's undo, which checks the process against the boot
    reference: the candidate is reinstated with its reference and the new
    file never loads."""
    scheduler = _weighted_scheduler(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "nexus_test_weights", SimpleNamespace(weight=WEIGHT)
    )
    model = scheduler.tp_worker.model_runner.model
    first_source = (
        "import sys\n"
        "def forward(self, *args, **kwargs):\n"
        "    sys.modules['nexus_test_weights'].weight.ptr = 0x2000\n"
        "    return 'first'\n"
    )
    first, first_digest = _named_forward(tmp_path, "first", first_source)
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )
    assert model.forward(1, 2, 3) == "first"
    second, second_digest = _named_forward(tmp_path, "second", _serves("second"))

    with pytest.raises(RuntimeError, match="undo failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=second,
            forward_sha256=second_digest,
        )

    record = _rank_record(tmp_path, "candidate-b1")
    assert record["status"] == "undo failed"
    assert "parameter layout: 1 moved (lm_head.weight)" in record["ranks_failed"]["0"]
    assert "load" not in record and "rollback" not in record
    assert forward_module._forward_installed(scheduler)
    assert forward_module._forward_swap_active(scheduler)


def test_a_replacement_whose_new_teardown_raises_rolls_back_and_is_untrusted(
    tmp_path, monkeypatch
):
    """A new file refused at the swap after defining a teardown() that
    raises still rolls back to the boot forward's graphs, and its record
    leaves the rank untrusted."""
    scheduler = _scheduler([])
    runner = scheduler.tp_worker.model_runner
    model = runner.model
    first, first_digest = _named_forward(tmp_path, "first", _serves("first"))
    _reload(
        scheduler,
        tmp_path,
        job="candidate-a1",
        forward=first,
        forward_sha256=first_digest,
    )
    second_source = (
        "def teardown():\n"
        "    raise ValueError('half undone')\n"
        "raise RuntimeError('built half')\n"
    )
    second, second_digest = _named_forward(tmp_path, "second", second_source)

    with pytest.raises(RuntimeError, match="swap failed on ranks"):
        _reload(
            scheduler,
            tmp_path,
            job="candidate-b1",
            forward=second,
            forward_sha256=second_digest,
        )

    record = _rank_record(tmp_path, "candidate-b1")
    assert record["status"] == "swap failed; rolled back"
    assert record["teardown"]["error"] == "ValueError('half undone')"
    assert record["teardown_left"] == "teardown() raised: ValueError('half undone')"
    assert "forward exec failed" in record["ranks_failed"]["0"]
    assert record["rollback"]["recaptured"] == ["target_decode"]
    assert runner.calls.count("recapture_decode") == 2
    assert not forward_module._forward_swap_active(scheduler)
    assert model.forward(1, 2, 3) == ("stock", 1)


def _progress_file(output_dir, rank, forward_ct, idle, paused=True):
    records._write_record(
        output_dir / "progress" / f"rank-{rank}.json",
        {"rank": rank, "forward_ct": forward_ct, "idle": idle, "paused": paused},
    )


def test_quiesce_accepts_a_paused_rank_that_still_holds_its_batch(tmp_path):
    # SGLang's in_place pause keeps the running batch, so is_fully_idle is
    # False; a counter that stands still across the settle is what counts.
    for rank in (0, 1):
        _progress_file(tmp_path, rank, 7, False)
    assert progress.verify_quiesced(tmp_path, (0, 1), sleep=lambda _: None) == {
        0: 7,
        1: 7,
    }


def test_quiesce_refuses_a_rank_sglang_has_not_paused(tmp_path):
    # A counter that stands still proves nothing about a rank whose
    # scheduler has not yet taken the pause the tokenizer only sent.
    _progress_file(tmp_path, 0, 7, False)
    _progress_file(tmp_path, 1, 7, False, paused=False)
    with pytest.raises(errors.ControlRefusal, match=r"rank 1 did not report"):
        progress.verify_quiesced(
            tmp_path, (0, 1), timeout_seconds=0, sleep=lambda _: None
        )


def test_quiesce_waits_for_a_rank_to_take_the_pause(tmp_path):
    _progress_file(tmp_path, 0, 7, False)
    _progress_file(tmp_path, 1, 7, False, paused=False)

    def rank_one_pauses(_):
        _progress_file(tmp_path, 1, 7, False)

    assert progress.verify_quiesced(tmp_path, (0, 1), sleep=rank_one_pauses) == {
        0: 7,
        1: 7,
    }


def test_quiesce_refuses_a_rank_whose_counter_moves(tmp_path):
    for rank in (0, 1):
        _progress_file(tmp_path, rank, 7, True)

    def rank_one_steps(_):
        _progress_file(tmp_path, 1, 8, True)

    with pytest.raises(errors.ControlRefusal, match=r"rank 1 advanced"):
        progress.verify_quiesced(tmp_path, (0, 1), sleep=rank_one_steps)


def test_the_watchdog_never_reads_a_paused_rank_as_idle(tmp_path):
    # An idle rank may stand still forever; one SGLang holds paused (a
    # mixed forward the route did not continue) must be restored in time.
    _progress_file(tmp_path, 0, 7, True, paused=False)
    _progress_file(tmp_path, 1, 7, True, paused=True)
    assert progress.sample_forward_progress(tmp_path, (0, 1)) == (
        {0: 7, 1: 7},
        {0: True, 1: False},
    )


def test_a_bystander_watchdog_waits_out_another_workers_reload(tmp_path):
    # Multi-tokenizer: the serving worker pauses only its own watchdog.
    # Every other worker sees the shared lock held and does not count a
    # reload longer than its deadline as a hang.
    from compiler_adapter.watchdog import _ForwardWatchdog

    lock_path = tmp_path / "control" / "hot-reload.lock"
    _progress_file(tmp_path, 0, 7, False)
    fired = []
    watchdog = _ForwardWatchdog(
        sample=lambda: progress.sample_forward_progress(tmp_path, (0,)),
        record=fired.append,
        stop_engine=lambda: fired.append("stopped"),
        timeout_seconds=10,
        poll_seconds=1,
        expected_ranks=(0,),
        busy=lambda: relay._file_lock_held(lock_path),
    )
    assert relay._file_lock_held(lock_path) is False
    held = asyncio.run(relay._acquire_file_lock(lock_path, 0))
    try:
        assert relay._file_lock_held(lock_path) is True
        assert watchdog.probe(now=0) is False
        assert watchdog.probe(now=1000) is False
    finally:
        relay._release_file_lock(held)
    assert relay._file_lock_held(lock_path) is False
    # The deadline counts from the release, then fires as before.
    assert watchdog.probe(now=1001) is False
    assert watchdog.probe(now=1005) is False
    assert fired == []
    assert watchdog.probe(now=1012) is True
    assert fired[-1] == "stopped"


def test_a_lock_probe_never_creates_the_lock(tmp_path):
    # Only a reload creates the lock; the watchdog's probe only reads its
    # state, so opening it for writing must not add O_CREAT
    # (sonle5/nexus-compiler#705).
    lock_path = tmp_path / "control" / "hot-reload.lock"
    lock_path.parent.mkdir()
    assert relay._file_lock_held(lock_path) is False
    assert not lock_path.exists()


def test_a_watchdog_survives_reloads_on_a_run_root_over_nfs(tmp_path):
    # On NFS an exclusive flock is a POSIX write lock: the kernel answers
    # EBADF for a descriptor not open for writing. The watchdog's probe
    # after the first reload created the lock file died there (G36 v8-v12).
    import errno
    import fcntl

    from compiler_adapter.watchdog import _ForwardWatchdog

    real_flock = fcntl.flock

    def nfs_flock(descriptor, operation):
        writable = fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE
        if operation & fcntl.LOCK_EX and writable == os.O_RDONLY:
            raise OSError(errno.EBADF, "Bad file descriptor")
        return real_flock(descriptor, operation)

    lock_path = tmp_path / "control" / "hot-reload.lock"
    _progress_file(tmp_path, 0, 7, True)
    watchdog = _ForwardWatchdog(
        sample=lambda: progress.sample_forward_progress(tmp_path, (0,)),
        record=lambda record: None,
        stop_engine=lambda: None,
        timeout_seconds=10,
        poll_seconds=1,
        expected_ranks=(0,),
        busy=lambda: relay._file_lock_held(lock_path),
    )
    with patch.object(fcntl, "flock", nfs_flock):
        for now in range(3):  # three reloads, each probed while held and after
            held = asyncio.run(relay._acquire_file_lock(lock_path, 0))
            try:
                assert relay._file_lock_held(lock_path) is True
                assert watchdog.probe(now=now) is False
            finally:
                relay._release_file_lock(held)
            assert relay._file_lock_held(lock_path) is False
            assert watchdog.probe(now=now) is False


def _gate(tmp_path, paused):
    records._write_record(
        tmp_path / "progress" / "rank-0.json",
        {
            "rank": 0,
            "forward_ct": 7,
            "idle": True,
            "paused": paused,
            "monotonic_ns": 20,
        },
    )
    return asyncio.run(
        relay._gate_on_forward_progress(
            output_dir=tmp_path,
            ranks=1,
            baseline={0: (None, 7, 5, True, True)},
            acknowledged_after_ns=10,
            timeout_seconds=0,
        )
    )


def test_a_fresh_idle_record_out_of_the_pause_proves_the_resume(tmp_path):
    assert _gate(tmp_path, paused=False)["evidence"] == {"0": "fresh_idle"}


def test_a_fresh_idle_record_still_paused_proves_nothing(tmp_path):
    # A paused loop keeps writing fresh idle records, so the gate waits
    # for one that left SGLang's pause.
    with pytest.raises(errors.ControlDeliveryError, match="rank 0 did not step"):
        _gate(tmp_path, paused=True)


# Ported from sonle5/nexus-compiler #513/#526 (tests/test_sglang_engine_control.py),
# without its fallback: this fork publishes the values, so a missing one
# fails loud instead of being re-derived.


@pytest.mark.parametrize("width, dp_size, ranks", [(2, 1, 2), (2, 2, 4), (3, 2, 6)])
def test_the_rank_count_reads_sglang_s_published_world(width, dp_size, ranks):
    # Each dp_size replica is its own WORLD of the published width; the
    # count is never a formula over tp, pp or attention DP (tp x pp here
    # would give 4).
    parallel = SimpleNamespace(
        tp_size=4, pp_size=1, dp_size=dp_size, launch_world_size=width
    )
    assert topology_module.global_rank_count(parallel) == ranks


class _Unset:
    """A Derived field SGLang has not set yet raises on read."""

    @property
    def launch_world_size(self):
        raise AttributeError("launch_world_size is not initialized")

    tp_size, pp_size, dp_size = 4, 1, 2


@pytest.mark.parametrize(
    "parallel",
    [_Unset(), SimpleNamespace(tp_size=4, pp_size=1, dp_size=2)],
    ids=["unset", "absent"],
)
def test_an_unpublished_world_fails_loud_rather_than_re_deriving(parallel):
    with pytest.raises(RuntimeError, match="SGLang published no launch_world_size"):
        topology_module.global_rank_count(parallel)


@pytest.mark.parametrize("attention", [True, False])
def test_an_unpublished_group_fails_loud_rather_than_re_deriving(attention):
    parallel = SimpleNamespace(
        attn_dp_enabled=attention, launch_world_size=8, tp_size=8, tp_rank=7
    )
    group = "attn_tp_group" if attention else "tp_group"
    with pytest.raises(RuntimeError, match=f"SGLang published no {group}"):
        topology_module.dp_leader_rank(parallel)


@pytest.mark.parametrize(
    "attention, group, leader", [(True, "attn_tp_group", 5), (False, "tp_group", 13)]
)
def test_the_leader_rank_is_sglang_s_published_group(attention, group, leader):
    parallel = SimpleNamespace(
        attn_dp_enabled=attention,
        attn_dp_size=2 if attention else 1,
        dp_rank=1,
        launch_world_size=8,
        tp_size=8,
        tp_rank=7,
        attn_tp_rank=1,
        **{group: SimpleNamespace(first_rank=5)},
    )
    assert topology_module.dp_leader_rank(parallel) == leader


def test_the_leader_under_attention_cp_is_the_first_cp_group_s_rank():
    # tp=8, attn_dp=2, attn_cp=2: rank 2 (dp 0, cp 1) sits in attn_tp_group
    # [2, 3]; SGLang's leader is attn_tp_rank == attn_cp_rank == 0, rank 0.
    parallel = SimpleNamespace(
        attn_dp_enabled=True,
        attn_dp_size=2,
        attn_cp_size=2,
        attn_cp_rank=1,
        attn_tp_size=2,
        launch_world_size=8,
        attn_tp_group=SimpleNamespace(first_rank=2),
    )
    assert topology_module.dp_leader_rank(parallel) == 0


@pytest.mark.parametrize(
    "published",
    [
        {"launch_world_size": 2, "launch_world_rank": 0},
        {"launch_world_size": 1, "launch_world_rank": 1},
    ],
)
def test_a_world_unlike_sglang_s_published_one_fails_the_boot(tmp_path, published):
    with pytest.raises(RuntimeError, match="SGLang published launch_world"):
        _scheduler_hook(tmp_path, {**_world(), **published})


def test_an_image_publishing_no_world_fails_the_boot(tmp_path):
    with pytest.raises(RuntimeError, match="SGLang published no"):
        _scheduler_hook(tmp_path, {})


@pytest.mark.parametrize(
    "attention, dp_rank, world_rank, expected",
    [(False, 0, 2, 2), (False, 1, 2, 6), (True, 1, 2, 2)],
    ids=["first-replica", "second-replica", "attention-dp"],
)
def test_a_rank_is_numbered_across_dp_replicas(
    attention, dp_rank, world_rank, expected
):
    # Each dp_size replica is its own WORLD of launch_world_size ranks, so
    # its world rank restarts at 0; one attention-DP WORLD holds them all.
    parallel = SimpleNamespace(
        attn_dp_enabled=attention, dp_rank=dp_rank, launch_world_size=4
    )
    assert topology_module.global_rank(parallel, world_rank) == expected


def test_an_unpublished_dp_rank_count_fails_loud_rather_than_re_deriving():
    parallel = SimpleNamespace(dp_size=2, attn_dp_size=2, launch_world_size=4)
    with pytest.raises(RuntimeError, match="SGLang published no num_dp_ranks"):
        topology_module.global_dp_size(parallel)


def test_two_replicas_world_rank_0_write_distinct_rank_files(tmp_path):
    # Replica 1's WORLD rank 0 is run-wide rank 1, so it neither overwrites
    # replica 0's files nor leaves rank 1's missing.
    published = {**_world(dp_ranks=2), "dp_size": 2, "dp_rank": 1}
    published["tp_group"] = SimpleNamespace(first_rank=0)
    [call] = _scheduler_hook(tmp_path, published)
    assert call["rank"] == 1
    assert call["leader_rank"] == 1
    assert call["leader_count"] == 2
    assert (tmp_path / "control" / "rpc" / "rank-1.json").exists()
    assert not (tmp_path / "control" / "rpc" / "rank-0.json").exists()


def test_an_image_publishing_no_world_group_fails_the_boot(tmp_path):
    published = _world()
    del published["world_group"]
    with pytest.raises(RuntimeError, match="SGLang published no world_group"):
        _scheduler_hook(tmp_path, published)
