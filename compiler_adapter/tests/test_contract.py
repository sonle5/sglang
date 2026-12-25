"""The adapter's side of nexus-compiler's ADAPTER.md contract (v1).

nexus-compiler reaches the adapter only through what ADAPTER.md lists, so
each name, status and record field below is pinned here by value: a rename
on this side alone would leave both suites green and every reload broken.
Ported from sonle5/nexus-compiler ``tests/test_adapter_contract.py``,
``tests/test_banked_candidate.py`` and ``tests/test_measurement.py``, which
stay there against nexus-compiler's in-repo copy.
"""

import asyncio
import itertools
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from compiler_adapter import (
    constants,
    forward,
    pause_vote,
    plugin,
    progress,
    request,
    routes,
    step_plugin,
    text_replay,
)

FORWARD = Path(__file__).parent / "fixtures" / "dsv41_r40" / "dsv41_identity_forward.py"
SHA = "69e051238b6bfbe37f8d779f39d52213d220d7a691006082a71f091a6a16e1c0"


@pytest.mark.parametrize(
    "value, expected",
    [
        (constants.ROUTE, "/compiler/hot_reload"),
        (constants.OUTPUT_DIR_ENV, "NEXUS_COMPILER_ENGINE_CONTROL_DIR"),
        (constants.MODULES_ENV, "NEXUS_COMPILER_ENGINE_CONTROL_MODULES"),
        (constants.BANKED_ENV, "NEXUS_COMPILER_BANKED_CANDIDATE"),
        (step_plugin.OUTPUT_DIR_ENV, "NEXUS_COMPILER_SGLANG_STEP_DIR"),
        (step_plugin.FLUSH_ENV, "NEXUS_COMPILER_SGLANG_STEP_FLUSH_SECONDS"),
        (constants.BASELINE_FORWARD_ATTR, "_compiler_baseline_forward"),
        (constants.RPC_METHOD, "compiler_hot_reload"),
        (constants.SWAP_AGREEMENT, "tp_group"),
        (constants.SWAP_REPLACES, "installed"),
        (constants.REPLAYS_TEXT, "replays_text"),
        (constants.REPLAY_TEXT_KEY, "replay_text"),
        (constants.ACTIVE_JOB_ENV, "NEXUS_COMPILER_ACTIVE_JOB"),
        (
            constants.WATCHDOG_SECONDS_ENV,
            "NEXUS_COMPILER_ENGINE_CONTROL_WATCHDOG_SECONDS",
        ),
        (
            constants.BANKED_ACTIVATION,
            "compiler banked candidate active: forward {sha256}",
        ),
        (step_plugin.SCHEMA_VERSION, "compiler.sglang_membership.v4"),
        (
            constants.RECAPTURE_ROLES,
            ("target_decode", "target_verify", "target_prefill"),
        ),
    ],
)
def test_contract_names(value, expected):
    assert value == expected


ADAPTER = Path(__file__).parent.parent


def test_the_plugin_entry_points_carry_the_compiler_s_names():
    # nexus-compiler's engines/sglang.json SGLANG_PLUGINS names these two.
    expected = {
        "compiler_engine_control": "compiler_adapter.plugin:install",
        "compiler_sglang_steps": "compiler_adapter.step_plugin:install",
    }
    manifest = json.loads((ADAPTER / "manifest.json").read_text())["entry_points"]
    assert {k: v for k, v in manifest.items() if k != "group"} == expected
    pyproject = (ADAPTER / "pyproject.toml").read_text()
    containerfile = (ADAPTER / "Containerfile").read_text()
    for name, target in expected.items():
        assert f'{name} = "{target}"' in pyproject
        assert f"names.get('{name}') == '{target}'" in containerfile


def _shipped_source() -> str:
    return "\n".join(
        path.read_text()
        for path in sorted(ADAPTER.rglob("*.py"))
        if not any(
            part == "tests" or part.startswith(".")
            for part in path.relative_to(ADAPTER).parts
        )
    )


def test_the_record_schemas_are_the_compiler_s_bumped_versions():
    # sonle5/nexus-compiler#588: each schema the adapter writes, exactly.
    import re

    assert set(re.findall(r"compiler\.[a-z_]+\.v\d+", _shipped_source())) == {
        "compiler.sglang_engine_control.v4",
        "compiler.sglang_hot_reload_recapture.v2",
        "compiler.control_last_rpc.v2",
        "compiler.sglang_hot_reload_transaction.v2",
        "compiler.forward_watchdog.v2",
        "compiler.forward_progress.v2",
        "compiler.prepare_request.v2",
        "compiler.sglang_membership.v4",
        "compiler.sglang_attach_profiler.v1",
    }


@pytest.mark.parametrize(
    "written", ['name="compiler-forward-watchdog",', 'f"compiler:sglang-step:r{']
)
def test_the_thread_and_step_marker_carry_the_compiler_s_name(written):
    assert written in _shipped_source()


def test_no_shipped_name_says_nexusprof():
    # sonle5/nexus-compiler#588: only provenance lines keep the old name.
    shipped = [
        path
        for path in ADAPTER.rglob("*")
        if path.is_file()
        and "tests" not in path.relative_to(ADAPTER).parts
        and not any(part.startswith(".") for part in path.relative_to(ADAPTER).parts)
        and path.suffix in {".py", ".json", ".toml", ""}
    ]
    assert shipped
    left = [
        f"{path.name}:{number}: {line.strip()}"
        for path in shipped
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
        if "nexusprof" in line.lower() and "ported from nexusprof" not in line.lower()
    ]
    assert left == []


@pytest.mark.parametrize("job", ["", "-x", ".x", "a/b", "../a", "a b"])
def test_a_job_that_is_not_a_plain_name_is_refused(job):
    with pytest.raises(ValueError, match="plain name"):
        request.parse_request({"job": job, "restore": True})


def test_a_plain_job_name_is_accepted():
    assert (
        request.parse_request({"job": "Null-1.a_b", "restore": True})[0] == "Null-1.a_b"
    )


def test_every_contract_role_can_be_recaptured():
    *_, roles = request.parse_request(
        {
            "job": "j",
            "restore": True,
            "recapture_roles": ["target_prefill", "target_decode", "target_verify"],
        }
    )
    assert roles == ("target_decode", "target_verify", "target_prefill")


# Banked boot (ADAPTER.md: <record_dir>/rank-<r>.json and the activation
# line, read by banked_candidate.proof).


class _Model:
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        return ("stock", input_ids)


def _scheduler(model):
    return types.SimpleNamespace(
        tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=model))
    )


@pytest.fixture
def banked(tmp_path, monkeypatch):
    distributed = types.SimpleNamespace(is_initialized=lambda: False)
    torch = types.ModuleType("torch")
    torch.distributed = distributed
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    records = tmp_path / "records"
    monkeypatch.setenv(
        constants.BANKED_ENV,
        json.dumps({"path": str(FORWARD), "sha256": SHA, "record_dir": str(records)}),
    )
    return records


def test_the_boot_capture_serves_the_banked_forward_and_records_it(banked, capsys):
    captured = []

    def capture(scheduler):
        captured.append(scheduler.tp_worker.model_runner.model.forward([1], [0], None))

    forward._around_init_all_cuda_graphs(capture, _scheduler(_Model()))

    assert captured == [("stock", [1])]  # identity: the stock result
    assert json.loads((banked / "rank-0.json").read_text()) == {
        "sha256": SHA,
        "rank": 0,
        "active": True,
        "capture_calls": 1,
    }
    assert (
        "compiler banked candidate active: forward " + SHA
    ) in capsys.readouterr().err.splitlines()


def test_a_capture_that_never_calls_the_forward_is_recorded_inactive(banked, capsys):
    forward._around_init_all_cuda_graphs(lambda scheduler: None, _scheduler(_Model()))

    assert json.loads((banked / "rank-0.json").read_text()) == {
        "sha256": SHA,
        "rank": 0,
        "active": False,
        "capture_calls": 0,
    }
    assert "banked candidate active" not in capsys.readouterr().err


def test_a_changed_file_is_refused_before_the_capture(banked, monkeypatch, capsys):
    # Ported from nexus-compiler tests/test_banked_candidate.py (deleted in
    # #535): a file that no longer matches its sha256 is neither served nor
    # recorded, and the capture never runs.
    monkeypatch.setenv(
        constants.BANKED_ENV,
        json.dumps(
            {"path": str(FORWARD), "sha256": "0" * 64, "record_dir": str(banked)}
        ),
    )
    model = _Model()
    stock = model.forward
    with pytest.raises(RuntimeError, match=f"is {SHA}, not 0000"):
        forward._around_init_all_cuda_graphs(
            lambda scheduler: pytest.fail("captured"), _scheduler(model)
        )
    assert model.forward == stock
    assert not hasattr(model, constants.BASELINE_FORWARD_ATTR)
    assert not banked.exists()
    assert "banked candidate active" not in capsys.readouterr().err


def _install(monkeypatch, env: dict) -> dict:
    """``plugin.install()`` under ``env``; the hooks it registered."""
    registered = {}
    registry = types.SimpleNamespace(
        register=lambda target, hook, kind: registered.__setitem__(target, kind)
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        types.SimpleNamespace(
            HookRegistry=registry,
            HookType=types.SimpleNamespace(
                AFTER="after", BEFORE="before", AROUND="around"
            ),
        ),
    )
    monkeypatch.setattr(plugin, "_installed", False)
    for name in (constants.OUTPUT_DIR_ENV, constants.BANKED_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    plugin.install()
    return registered


# Every boot installs the attention-DP pause vote (pause_vote.py).
PAUSE_VOTE_HOOKS = {
    pause_vote._TAKE_INPUTS_TARGET: "around",
    pause_vote._MAY_LAUNCH_TARGET: "around",
    pause_vote._INIT_DP_ATTN_TARGET: "after",
    pause_vote._PREPARE_TARGET: "around",
    pause_vote._LOCAL_ROW_TARGET: "around",
    pause_vote._FALLBACK_ROW_TARGET: "around",
    pause_vote._ALL_GATHER_TARGET: "after",
}


def test_a_banked_forward_alone_installs_the_boot_capture_hook_without_control(
    monkeypatch,
):
    assert _install(monkeypatch, {constants.BANKED_ENV: "{}"}) == {
        constants._SET_GPU_PROC_AFFINITY_TARGET: "around",
        **PAUSE_VOTE_HOOKS,
        constants._INIT_ALL_CUDA_GRAPHS_TARGET: "around",
    }


def test_install_without_either_variable_installs_only_the_boot_hooks(monkeypatch):
    # A published launch is placed, and pauses, as a controlled boot does
    # (affinity.py, pause_vote.py).
    assert _install(monkeypatch, {}) == {
        constants._SET_GPU_PROC_AFFINITY_TARGET: "around",
        **PAUSE_VOTE_HOOKS,
    }


def test_engine_control_hooks_the_scheduler_rpc_handler(monkeypatch, tmp_path):
    # The swap is answered from SGLang's own handle_rpc_request, so the
    # route needs no channel of its own; no worker class is loaded here,
    # so its init hook is skipped.
    monkeypatch.delitem(sys.modules, "sglang.srt.server_args", raising=False)
    assert _install(monkeypatch, {constants.OUTPUT_DIR_ENV: str(tmp_path)}) == {
        constants._SET_GPU_PROC_AFFINITY_TARGET: "around",
        **PAUSE_VOTE_HOOKS,
        constants._SCHEDULER_INIT_TARGET: "after",
        constants._HANDLE_RPC_TARGET: "around",
        constants._HTTP_SETUP_TARGET: "before",
    }


@pytest.mark.parametrize("variable", [constants.OUTPUT_DIR_ENV, constants.BANKED_ENV])
def test_install_turns_bytecode_writing_off(monkeypatch, tmp_path, variable):
    # A rewritten forward must not be shadowed by a .pyc written beside it.
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    _install(
        monkeypatch,
        {variable: str(tmp_path) if variable == constants.OUTPUT_DIR_ENV else "{}"},
    )
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
    assert sys.dont_write_bytecode is True


def test_install_without_either_variable_leaves_bytecode_alone(monkeypatch):
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    _install(monkeypatch, {})
    assert "PYTHONDONTWRITEBYTECODE" not in os.environ
    assert sys.dont_write_bytecode is False


# The step sidecars (ADAPTER.md: <step dir>/sglang-*.jsonl, read by
# adapter.read_membership).


def _row(event, sequence, **fields):
    return {
        "schema_version": step_plugin.SCHEMA_VERSION,
        "event": event,
        "pid": 7,
        "process_nonce": "n",
        "sequence": sequence,
        "marker": f"m{sequence}",
        "mode": "DECODE",
        "epoch_ns": sequence,
        "monotonic_ns": sequence,
        **fields,
    }


def _steps(tmp_path, rows) -> list[dict]:
    (tmp_path / "sglang-p7-n.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    return step_plugin.read_membership(tmp_path)["steps"]


def test_a_step_with_one_start_and_one_end_is_valid(tmp_path):
    (step,) = _steps(
        tmp_path, [_row("step_start", 1), _row("step_end", 1, status="ok")]
    )
    assert step["valid"] is True


@pytest.mark.parametrize("event", ["step_start", "step_end", "step_result"])
def test_a_duplicated_row_invalidates_its_step(tmp_path, event):
    rows = [
        _row("step_start", 1),
        _row("step_end", 1, status="ok"),
        _row("step_result", 1),
    ]
    rows.append(dict(next(row for row in rows if row["event"] == event)))
    (step,) = _steps(tmp_path, rows)
    assert step["valid"] is False


# The route (ADAPTER.md: 409 is a refusal the engine survives; anything
# else leaves the engine untrusted).


class _Stub:
    """Stands in for the watchdog, which needs an engine."""

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    def start(self):
        pass

    def pause(self):
        pass

    def resume(self):
        pass


ADMIN_FORCE = "admin_force"
SHORT_DEADLINE_S = 2
# Longer than SHORT_DEADLINE_S: a stub that sleeps this long is a control
# call that never answers within the route's deadline.
NEVER_S = 6


class _TokenizerManager:
    """SGLang's ``TokenizerManager``, reduced to the three calls the route
    makes, with schedulers that answer the way the plugin's hook does:
    each rank writes its reload record and its next progress record."""

    def __init__(self, output_dir: Path, ranks: int):
        self.output_dir = output_dir
        self.ranks = ranks
        self.calls = []
        self.reply = types.SimpleNamespace(success=True, message="")
        self.rpc_error = None
        self.status = "reloaded"
        self.record_extra = {}
        self.forward_ct = 0
        self.paused = False
        # SGLang starts handle_loop on a worker's first request, and under
        # tokenizer_worker_num > 1 only handle_loop answers a pause or a
        # continue. A worker that has served no request has no loop.
        self.event_loop = None
        self._progress()

    def auto_create_handle_loop(self):
        self.event_loop = asyncio.get_running_loop()

    async def _through_router(self):
        if self.event_loop is None:
            # No handle_loop reads the router's broadcast: SGLang's future
            # is never resolved.
            await asyncio.get_running_loop().create_future()

    def _progress(self):
        for rank in range(self.ranks):
            path = self.output_dir / "progress" / f"rank-{rank}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "rank": rank,
                        "forward_ct": self.forward_ct,
                        "idle": False,
                        "paused": self.paused,
                        "monotonic_ns": 0,
                    }
                )
            )

    async def pause_generation(self, request):
        self.calls.append(("pause", request))
        await self._through_router()
        self.paused = True
        self._progress()

    async def continue_generation(self, request):
        self.calls.append(("continue", request))
        await self._through_router()
        self.paused = False
        self.forward_ct += 1
        self._progress()

    async def collective_rpc(self, request):
        self.calls.append(("rpc", request))
        if self.rpc_error is not None:
            raise self.rpc_error
        parameters = request["parameters"]
        directory = self.output_dir / parameters["job"] / parameters["attempt"]
        directory.mkdir(parents=True, exist_ok=True)
        for rank in range(self.ranks):
            (directory / f"rank-{rank}.json").write_text(
                json.dumps(
                    {
                        "rank": rank,
                        "status": self.status,
                        "modules": ["m"],
                        "adopted": ["m"],
                        **self.record_extra,
                    }
                )
            )
        return self.reply

    def kinds(self):
        return [kind for kind, _ in self.calls]


def _mount(app, tmp_path, ranks):
    routes._mount_route(app, tmp_path, ranks, leaders=ranks)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """The modules the route imports from SGLang, reduced to what it calls."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    levels = {}
    tokenizer_manager = _TokenizerManager(tmp_path, 1)
    modules = {
        "sglang.srt.utils.auth": types.SimpleNamespace(
            AUTH_LEVELS=levels, AuthLevel=types.SimpleNamespace(ADMIN_FORCE=ADMIN_FORCE)
        ),
        "sglang.srt.utils.json_response": types.SimpleNamespace(
            ORJSONResponse=JSONResponse
        ),
        "sglang.srt.managers.io_struct": types.SimpleNamespace(
            RpcReqInput=dict,
            PauseGenerationReqInput=dict,
            ContinueGenerationReqInput=dict,
        ),
        "sglang.srt.entrypoints.http_server": types.SimpleNamespace(
            get_global_state=lambda: types.SimpleNamespace(
                tokenizer_manager=tokenizer_manager
            )
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    # A control call that never answers fails its test here instead of
    # hanging the suite for the production deadline.
    monkeypatch.setattr(routes, "REPLY_TIMEOUT_S", SHORT_DEADLINE_S)
    monkeypatch.setattr(routes, "_ForwardWatchdog", _Stub)
    # The file checks have their own tests; here every rank is stopped and
    # prepared, so the route goes on to the swap.
    monkeypatch.setattr(routes, "verify_quiesced", lambda *args: {})
    monkeypatch.setattr(
        routes, "await_prepared", lambda output_dir, ranks, op: {"op": op}
    )
    app = FastAPI()
    _mount(app, tmp_path, 1)
    return types.SimpleNamespace(
        app=app, levels=levels, tokenizer_manager=tokenizer_manager
    )


def _post(app, body):
    from fastapi.testclient import TestClient

    return TestClient(app).post(constants.ROUTE, json=body)


def test_the_route_is_declared_admin_only(engine, tmp_path):
    assert engine.levels == {constants.ROUTE: ADMIN_FORCE}
    assert [
        route.path for route in engine.app.routes if constants.ROUTE == route.path
    ] == [constants.ROUTE]


def test_a_malformed_body_is_400(engine):
    answer = _post(engine.app, {"job": "../x", "restore": True})
    assert answer.status_code == 400
    assert "plain name" in answer.json()["error"]
    assert "replays_text" not in answer.json()
    assert engine.tokenizer_manager.calls == []


def test_the_route_declares_text_replay_when_every_rank_declares_it(engine, tmp_path):
    body = _post(engine.app, {"job": "j", "stock_forward": True}).json()
    assert "replays_text" not in body
    text_replay.write_capability(tmp_path, 0, None)
    body = _post(engine.app, {"job": "j", "stock_forward": True}).json()
    assert "replays_text" not in body
    text_replay.write_capability(tmp_path, 0, constants.REPLAY_TEXT_KEY)
    body = _post(engine.app, {"job": "j", "stock_forward": True}).json()
    assert body["replays_text"] == constants.REPLAY_TEXT_KEY
    assert body["swap_replaces"] == "installed"


def test_text_replay_is_declared_only_when_every_rank_declares_the_same_key(
    engine, tmp_path
):
    from fastapi import FastAPI

    app = FastAPI()
    _mount(app, tmp_path, 2)
    engine.tokenizer_manager.ranks = 2
    text_replay.write_capability(tmp_path, 0, constants.REPLAY_TEXT_KEY)
    body = _post(app, {"job": "j", "stock_forward": True}).json()
    assert "replays_text" not in body
    text_replay.write_capability(tmp_path, 1, "other_key")
    body = _post(app, {"job": "j", "stock_forward": True}).json()
    assert "replays_text" not in body
    text_replay.write_capability(tmp_path, 1, constants.REPLAY_TEXT_KEY)
    body = _post(app, {"job": "j", "stock_forward": True}).json()
    assert body["replays_text"] == constants.REPLAY_TEXT_KEY


def test_a_swap_pauses_in_place_sends_one_control_request_and_continues(engine):
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == 200, body
    manager = engine.tokenizer_manager
    assert manager.kinds() == ["pause", "rpc", "continue"]
    assert manager.calls[0][1] == {"mode": "in_place"}
    rpc = manager.calls[1][1]
    assert rpc["method"] == constants.RPC_METHOD
    assert rpc["parameters"] == {
        "restore": False,
        "job": "j",
        "attempt": body["attempt"],
        "stock_forward": True,
    }
    assert manager.calls[2][1] == {"torch_empty_cache": False}
    assert body["pause"] == {"mode": "in_place"}
    assert body["resumed"] is True
    assert body["progress_gate"]["evidence"] == {"0": "forward_progress"}
    assert body["swap_agreement"] == "tp_group"  # sonle5/nexus-compiler#823
    assert body["swap_replaces"] == "installed"  # a load replaces an installed one
    for gone in (
        "control_fanout",
        "scheduler_drain",
        "scheduler_pause",
        "schedulers_resumed",
        "tokenizers_resumed",
    ):
        assert gone not in body


def test_recapture_roles_travel_as_a_json_string(engine):
    # RpcReqInput.parameters holds scalars only.
    answer = _post(
        engine.app,
        {"job": "j", "stock_forward": True, "recapture_roles": ["target_decode"]},
    )
    assert answer.status_code == 200, answer.json()
    parameters = engine.tokenizer_manager.calls[1][1]["parameters"]
    assert json.loads(parameters["recapture_roles"]) == ["target_decode"]


def test_a_failed_merged_reply_is_409_and_resumes(engine):
    # SGLang merges every rank's answer; a failure on any rank is the
    # candidate's, and the undo left the previous forward serving.
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="rank 1: boom")
    manager.status = "swap failed"
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    assert answer.status_code == 409
    assert answer.json()["message"] == "rank 1: boom"
    assert answer.json()["resumed"] is True
    assert answer.json()["swap_agreement"] == "tp_group"  # on every answer
    assert answer.json()["swap_replaces"] == "installed"  # on every answer
    assert manager.kinds() == ["pause", "rpc", "continue"]


def test_a_swap_stage_failure_is_undone_so_it_is_409_and_resumes(engine):
    # hot_reload undoes a failed swap on every rank before it raises, so a
    # rank group that failed after prepare still leaves the previous
    # forward serving: the candidate's 409, and generation continues.
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="swap failed")
    manager.status = "swap failed"
    manager.record_extra = {"ranks_failed": {"0": "boom"}}
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == 409
    assert body["safe_to_resume"] is True and "untrusted" not in body
    assert body["error"] == "rank group failed: rank 0: boom"
    assert body["resumed"] is True
    assert manager.kinds() == ["pause", "rpc", "continue"]


def test_a_swap_failure_whose_undo_left_torch_state_stays_paused(engine):
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="swap failed")
    manager.status = "swap failed"
    manager.record_extra = {
        "ranks_failed": {"0": "boom"},
        "process_state_left": ["parameter layout: 1 moved (w)"],
    }
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["safe_to_resume"] is False and body["untrusted"] is True
    assert manager.kinds() == ["pause", "rpc"]


def test_an_undo_failure_is_untrusted_with_refused_at_undo(engine):
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="undo failed")
    manager.status = "undo failed"
    manager.record_extra = {
        "replaced": {"restored": True},
        "ranks_failed": {
            "0": "RuntimeError('process state drifted: torch "
            "float32_matmul_precision: highest -> medium')"
        },
    }
    answer = _post(engine.app, {"job": "b", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["refused_at"] == "undo"
    assert body["untrusted"] is True and body["safe_to_resume"] is False
    assert "float32_matmul_precision" in body["error"]
    assert manager.kinds() == ["pause", "rpc"]


def test_an_undo_failure_without_a_rank_failure_names_its_undo_error(engine):
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="undo failed")
    manager.status = "undo failed"
    manager.record_extra = {
        "replaced": {"restored": True},
        "undo_error": "RuntimeError('the group gather died')",
    }
    answer = _post(engine.app, {"job": "b", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["refused_at"] == "undo"
    assert body["error"].startswith("undo failed: rank 0: ")
    assert "gather died" in body["error"]


def test_an_undo_gather_death_without_a_rank_failure_names_the_reply_message(engine):
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="undo")
    manager.status = None
    manager.record_extra = {"replaced": {"restored": True}}
    answer = _post(engine.app, {"job": "b", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["refused_at"] == "undo"
    assert body["untrusted"] is True and body["safe_to_resume"] is False
    assert body["error"] == "undo"
    assert manager.kinds() == ["pause", "rpc"]


def test_undo_failed_is_read_by_rank():
    records = [
        {
            "rank": 0,
            "status": "reloaded",
            "replaced": {"restored": True},
            "undo_group": [{"stage": "undo"}],
        },
        {
            "rank": 1,
            "status": "undo failed",
            "replaced": {"restored": True},
            "undo_error": "RuntimeError('torch state moved')",
        },
        {"rank": 2, "status": None, "replaced": {"restored": True}},
    ]
    assert routes._undo_failed(records) == {
        "1": "RuntimeError('torch state moved')",
        "2": "",
    }
    assert routes._undo_failed(records[:1]) == {}


def test_a_failed_reply_after_some_ranks_committed_stays_paused(engine):
    # Under pp>1 each stage runs its own transaction in turn and SGLang
    # folds the verdicts, so an earlier stage can commit before a later
    # one refuses: no one forward serves, and the engine is not handed back.
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="stage 1: boom")
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["mixed_forward"] == ["0"]
    assert body["safe_to_resume"] is False and body["untrusted"] is True
    assert manager.kinds() == ["pause", "rpc"]


def test_a_restore_recovers_an_engine_a_mixed_swap_left_paused(engine):
    # The route keeps nothing from the 503: the lock and the prepare request
    # are released, so the agent's restore runs as any other swap, pausing
    # an engine SGLang already holds paused, and continues on success.
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="stage 1: boom")
    assert _post(engine.app, {"job": "j", "stock_forward": True}).status_code == (
        constants.UNTRUSTED_STATUS
    )
    manager.reply = types.SimpleNamespace(success=True, message="")
    answer = _post(engine.app, {"job": "r", "restore": True})
    body = answer.json()
    assert answer.status_code == 200, body
    assert body["resumed"] is True and "mixed_forward" not in body
    assert manager.kinds() == ["pause", "rpc", "pause", "rpc", "continue"]
    assert manager.calls[3][1]["parameters"]["restore"] is True


def test_a_refused_restore_leaves_a_mixed_engine_paused(engine, monkeypatch):
    # The 503 left SGLang holding the engine paused on no one forward. A
    # restore refused before its swap returns nothing to a baseline, so it
    # must not continue the engine the 503 stopped.
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="stage 1: boom")
    assert _post(engine.app, {"job": "j", "stock_forward": True}).status_code == (
        constants.UNTRUSTED_STATUS
    )

    def unprepared(*args):
        raise routes.ControlRefusal("rank 0 did not acknowledge prepare")

    monkeypatch.setattr(routes, "await_prepared", unprepared)
    answer = _post(engine.app, {"job": "r", "restore": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS, body
    assert body["safe_to_resume"] is False and body["untrusted"] is True
    assert body["held_paused"] == [0]
    assert "resumed" not in body
    assert manager.kinds() == ["pause", "rpc", "pause"]


def test_a_refusal_after_a_continued_refusal_still_resumes(engine, monkeypatch):
    # SGLang's paused flag in the progress records lags a continue until
    # each loop passes again. A second refusal in that window must not
    # read the engine as held paused: this route continued it.
    manager = engine.tokenizer_manager
    continue_generation = manager.continue_generation

    async def lagging(request):
        manager.calls.append(("continue", request))

    def unprepared(*args):
        raise routes.ControlRefusal("rank 0 did not acknowledge prepare")

    monkeypatch.setattr(routes, "await_prepared", unprepared)
    manager.continue_generation = lagging
    assert _post(engine.app, {"job": "j", "stock_forward": True}).status_code == 409
    manager.continue_generation = continue_generation
    answer = _post(engine.app, {"job": "k", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == 409, body
    assert body["resumed"] is True and "held_paused" not in body
    assert manager.kinds() == ["pause", "continue", "pause", "continue"]


def test_a_restore_after_a_held_continue_continues_again(engine, monkeypatch):
    # Once a swap continues the held engine, the hold is over: a later
    # refusal is the candidate's 409, and generation resumes.
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="stage 1: boom")
    _post(engine.app, {"job": "j", "stock_forward": True})
    manager.reply = types.SimpleNamespace(success=True, message="")
    assert _post(engine.app, {"job": "r", "restore": True}).status_code == 200

    def unprepared(*args):
        raise routes.ControlRefusal("rank 0 did not acknowledge prepare")

    monkeypatch.setattr(routes, "await_prepared", unprepared)
    body = _post(engine.app, {"job": "k", "stock_forward": True}).json()
    assert body["resumed"] is True and "held_paused" not in body


@pytest.mark.parametrize(
    "failure", [RuntimeError("socket gone"), asyncio.TimeoutError()]
)
def test_a_control_request_without_a_reply_is_untrusted_and_stays_paused(
    engine, failure
):
    manager = engine.tokenizer_manager
    manager.rpc_error = failure
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["untrusted"] is True
    assert body["safe_to_resume"] is False
    assert "missing_reply" in body
    assert manager.kinds() == ["pause", "rpc"]


def test_a_refusal_before_the_swap_is_409_and_safe_to_resume(engine, monkeypatch):
    # A rank still moving its counter under the pause is refused before
    # any scheduler is sent the swap, and generation continues.
    def still_stepping(*args):
        raise routes.ControlRefusal("rank 0 advanced its forward counter")

    monkeypatch.setattr(routes, "verify_quiesced", still_stepping)
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    assert answer.status_code == 409
    assert answer.json()["safe_to_resume"] is True
    assert answer.json()["refused_at"] == "quiesce"
    assert "untrusted" not in answer.json()
    assert engine.tokenizer_manager.kinds() == ["pause", "continue"]


def test_sglang_45_turn_24_s_restore_is_refused_at_the_quiesce_check(
    engine, monkeypatch, tmp_path
):
    """sonle5/sglang#45 turn 24's restore, on two ranks that never reported
    SGLang's pause, answers its recorded error. The refusal reached no
    rank, so generation resumes and the answer names its check:
    nexus-compiler#722 drains and asks again for a restore refused there."""
    from fastapi import FastAPI

    manager = engine.tokenizer_manager
    manager.ranks = 2
    manager._progress()

    async def unheard(request):
        manager.calls.append(("pause", request))

    manager.pause_generation = unheard
    # The real check, its 20 s deadline passed on a clock that moves 5 s a read.
    clock = itertools.count(0, 5)
    monkeypatch.setattr(
        progress,
        "time",
        types.SimpleNamespace(
            monotonic=lambda: next(clock), monotonic_ns=time.monotonic_ns
        ),
    )
    monkeypatch.setattr(routes, "verify_quiesced", progress.verify_quiesced)
    app = FastAPI()
    _mount(app, tmp_path, 2)

    answer = _post(app, {"job": "job-699ab0cc-restore", "restore": True})

    body = answer.json()
    assert answer.status_code == 409, body
    assert body["error"] == (
        "rank 0 did not report SGLang's pause within 20 s (ranks [0, 1] unpaused)"
    )
    assert body["refused_at"] == "quiesce"
    assert body["safe_to_resume"] is True and body["resumed"] is True
    assert "untrusted" not in body
    assert manager.kinds() == ["pause", "continue"]


def test_a_refusal_at_the_prepare_ack_names_no_quiesce_check(engine, monkeypatch):
    def unprepared(*args):
        raise routes.ControlRefusal("rank 0 did not acknowledge prepare")

    monkeypatch.setattr(routes, "await_prepared", unprepared)
    answer = _post(engine.app, {"job": "j", "restore": True})
    assert answer.status_code == 409
    assert "refused_at" not in answer.json()


def test_a_teardown_left_by_any_rank_is_untrusted_and_stays_paused(engine):
    # nexus-compiler#722: a candidate's teardown() that raised, or that ran
    # in a restore its rank group failed, leaves neither forward serving.
    manager = engine.tokenizer_manager
    manager.reply = types.SimpleNamespace(success=False, message="swap failed")
    manager.status = "swap failed"
    manager.record_extra = {
        "ranks_failed": {
            "0": "RuntimeError('teardown() raised: ValueError: half undone')"
        },
        "teardown_left": "teardown() raised: ValueError('half undone')",
    }
    answer = _post(engine.app, {"job": "r", "restore": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS, body
    assert body["teardown_left"] == {
        "0": "teardown() raised: ValueError('half undone')"
    }
    assert body["safe_to_resume"] is False and body["untrusted"] is True
    assert manager.kinds() == ["pause", "rpc"]


def test_a_teardown_left_is_named_in_an_answer_without_a_reply(engine):
    # #49 review F2: the collective's reply never came, so the answer is
    # untrusted already; it still names the rank whose teardown() raised.
    manager = engine.tokenizer_manager
    manager.record_extra = {"teardown_left": "teardown() raised: ValueError('x')"}
    collective_rpc = manager.collective_rpc

    async def lost(request):
        await collective_rpc(request)
        raise RuntimeError("socket gone")

    manager.collective_rpc = lost
    answer = _post(engine.app, {"job": "r", "restore": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS, body
    assert body["teardown_left"] == {"0": "teardown() raised: ValueError('x')"}
    assert body["untrusted"] is True and body["safe_to_resume"] is False


def test_teardown_left_is_read_by_rank():
    records = [
        {"rank": 0, "status": "swap failed"},
        {
            "rank": 1,
            "status": "swap failed",
            "teardown_left": "teardown() ran, so the candidate cannot serve again",
        },
    ]
    assert routes._teardown_left(records) == {
        "1": "teardown() ran, so the candidate cannot serve again"
    }
    assert routes._teardown_left(records[:1]) == {}


def test_the_sleeping_polls_run_off_the_event_loop(engine, monkeypatch):
    # verify_quiesced and await_prepared sleep for seconds; on the loop
    # they would stall every request this tokenizer worker serves.
    threads = {}
    manager = engine.tokenizer_manager
    pause = manager.pause_generation

    async def on_loop(request):
        threads["loop"] = threading.get_ident()
        await pause(request)

    def poll(name, result):
        def run(*args):
            threads[name] = threading.get_ident()
            return result

        return run

    manager.pause_generation = on_loop
    monkeypatch.setattr(routes, "verify_quiesced", poll("quiesce", {}))
    monkeypatch.setattr(routes, "await_prepared", poll("prepare", {}))
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    assert answer.status_code == 200, answer.json()
    assert threads["loop"] not in (threads["quiesce"], threads["prepare"])


@pytest.mark.parametrize(
    "failure", [RuntimeError("router gone"), asyncio.TimeoutError()]
)
def test_a_failed_continue_after_the_swap_is_untrusted(engine, failure):
    # The candidate is installed: neither a refusal (409) nor a retry.
    manager = engine.tokenizer_manager
    continues = []

    async def broken(request):
        continues.append(request)
        raise failure

    manager.continue_generation = broken
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["resumed"] is False
    assert body["untrusted"] is True
    assert repr(failure) == body["resume_error"]
    assert "progress_gate" not in body
    assert len(continues) == 1


@pytest.mark.parametrize(
    "failure", [RuntimeError("router gone"), asyncio.TimeoutError()]
)
def test_a_pause_without_an_answer_is_untrusted_not_a_refusal(engine, failure):
    # Nothing was swapped, but nobody knows which schedulers stopped: the
    # engine is in question, not the candidate, so this is never a 409.
    # Generation is still continued, which an unpaused rank ignores.
    manager = engine.tokenizer_manager

    async def stuck(request):
        manager.calls.append(("pause", request))
        raise failure

    manager.pause_generation = stuck
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["untrusted"] is True
    assert "pause_generation got no answer" in body["error"]
    assert body["resumed"] is True
    assert manager.kinds() == ["pause", "continue"]


def test_a_worker_that_served_no_request_still_reloads(engine):
    # sglang#25 measure-d30: both warmups landed on one tokenizer worker,
    # and the reload reached the other, whose pause waited out the
    # deadline. The route starts SGLang's handle_loop itself.
    manager = engine.tokenizer_manager
    assert manager.event_loop is None
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert answer.status_code == 200, body
    assert body["resumed"] is True
    assert manager.kinds() == ["pause", "rpc", "continue"]


def test_every_tokenizer_worker_mounts_the_same_route(engine, tmp_path):
    # Multiple tokenizer workers: no election and no relay. Each worker's
    # app serves the real route and reaches the schedulers through its own
    # TokenizerManager, which SGLang's router forwards.
    from fastapi import FastAPI

    second = FastAPI()
    _mount(second, tmp_path, 1)
    for app in (engine.app, second):
        # Each worker is its own process with its own TokenizerManager,
        # which has served no request: each app starts its own loop.
        engine.tokenizer_manager.event_loop = None
        answer = _post(app, {"job": "j", "stock_forward": True})
        assert answer.status_code == 200, answer.json()
    assert engine.tokenizer_manager.kinds() == ["pause", "rpc", "continue"] * 2
    assert not (tmp_path / "control" / "owner.json").exists()


def test_a_load_whose_undo_left_torch_state_is_not_a_refusal():
    # 409 says the previous forward serves; a rank whose undo could not put
    # torch's flags or a parameter back has no such forward.
    records = [
        {"rank": 0, "status": "swap failed"},
        {
            "rank": 1,
            "status": "swap failed",
            "process_state_left": ["parameter layout: 1 moved (w)"],
        },
    ]
    assert routes._process_state_left(records) == {
        "1": ["parameter layout: 1 moved (w)"]
    }
    assert routes._process_state_left(records[:1]) == {}


def _post_timed(app, body):
    import time

    started = time.monotonic()
    answer = _post(app, body)
    return answer, time.monotonic() - started


def test_a_pause_that_never_answers_is_bounded(engine, monkeypatch):
    # SGLang's pause has no deadline of its own; the route's is all that
    # stops a lost reply from holding the worker and the engine lock.
    monkeypatch.setattr(routes, "REPLY_TIMEOUT_S", 0.2)
    manager = engine.tokenizer_manager

    async def never(request):
        manager.calls.append(("pause", request))
        await asyncio.sleep(NEVER_S)

    manager.pause_generation = never
    answer, seconds = _post_timed(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert seconds < NEVER_S / 3, body
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert "pause_generation got no answer" in body["error"]
    assert "TimeoutError" in body["error"]
    assert manager.kinds() == ["pause", "continue"]


def test_a_continue_that_never_answers_is_bounded(engine, monkeypatch):
    monkeypatch.setattr(routes, "REPLY_TIMEOUT_S", 0.2)
    manager = engine.tokenizer_manager

    async def never(request):
        manager.calls.append(("continue", request))
        await asyncio.sleep(NEVER_S)

    manager.continue_generation = never
    answer, seconds = _post_timed(engine.app, {"job": "j", "stock_forward": True})
    body = answer.json()
    assert seconds < NEVER_S / 3, body
    assert answer.status_code == constants.UNTRUSTED_STATUS
    assert body["resumed"] is False and body["untrusted"] is True
    assert "TimeoutError" in body["resume_error"]
    assert manager.kinds() == ["pause", "rpc", "continue"]


def test_other_workers_watchdogs_skip_while_an_attempt_holds_the_lock(
    engine, monkeypatch
):
    # Each worker's watchdog is busy exactly while some worker's attempt
    # holds the engine lock, so a reload is never read as a hang.
    made = []

    def watchdog(*args, **kwargs):
        made.append(_Stub(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(routes, "_ForwardWatchdog", watchdog)
    manager = engine.tokenizer_manager
    pause = manager.pause_generation
    during = []

    async def pause_and_look(request):
        during.append(made[0].kwargs["busy"]())
        await pause(request)

    manager.pause_generation = pause_and_look
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    assert answer.status_code == 200, answer.json()
    assert during == [True]
    assert made[0].kwargs["busy"]() is False
