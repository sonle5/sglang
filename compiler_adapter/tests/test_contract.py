"""The adapter's side of nexus-compiler's ADAPTER.md contract (v1).

nexus-compiler reaches the adapter only through what ADAPTER.md lists, so
each name, status and record field below is pinned here by value: a rename
on this side alone would leave both suites green and every reload broken.
Ported from sonle5/nexus-compiler ``tests/test_adapter_contract.py``,
``tests/test_banked_candidate.py`` and ``tests/test_measurement.py``, which
stay there against nexus-compiler's in-repo copy.
"""

import json
import sys
import types
from pathlib import Path

import pytest

from compiler_adapter import (
    constants,
    forward,
    plugin,
    relay,
    request,
    routes,
    step_plugin,
)

FORWARD = Path(__file__).parent / "fixtures" / "dsv41_r40" / "dsv41_identity_forward.py"
SHA = "92ca61c29ab114d27d1067f6a4e5a5b031b21b2f95a8aa783fb26bf24b0b5337"


@pytest.mark.parametrize(
    "value, expected",
    [
        (constants.ROUTE, "/nexusprof/hot_reload"),
        (constants.OUTPUT_DIR_ENV, "NEXUSPROF_ENGINE_CONTROL_DIR"),
        (constants.MODULES_ENV, "NEXUSPROF_ENGINE_CONTROL_MODULES"),
        (constants.BANKED_ENV, "NEXUSPROF_BANKED_CANDIDATE"),
        (step_plugin.OUTPUT_DIR_ENV, "NEXUSPROF_SGLANG_STEP_DIR"),
        (constants.BASELINE_FORWARD_ATTR, "_nexusprof_baseline_forward"),
        (
            constants.RECAPTURE_ROLES,
            ("target_decode", "target_verify", "target_prefill"),
        ),
    ],
)
def test_contract_names(value, expected):
    assert value == expected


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
        "nexusprof banked candidate active: forward " + SHA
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


def test_a_banked_forward_alone_installs_only_the_boot_capture_hook(monkeypatch):
    assert _install(monkeypatch, {constants.BANKED_ENV: "{}"}) == {
        constants._INIT_ALL_CUDA_GRAPHS_TARGET: "around"
    }


def test_install_without_either_variable_installs_nothing(monkeypatch):
    assert _install(monkeypatch, {}) == {}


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
    """Stands in for the RPC worker and the watchdog, which need an engine."""

    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def pause(self):
        pass

    def resume(self):
        pass


ADMIN_FORCE = "admin_force"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """The modules the route imports from SGLang, reduced to what it calls."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI

    levels = {}
    tokenizer_manager = types.SimpleNamespace(pauses=[])

    async def pause_generation(request):
        tokenizer_manager.pauses.append(request)

    tokenizer_manager.pause_generation = pause_generation
    modules = {
        "sglang.srt.utils.auth": types.SimpleNamespace(
            AUTH_LEVELS=levels, AuthLevel=types.SimpleNamespace(ADMIN_FORCE=ADMIN_FORCE)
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
    monkeypatch.setattr(routes, "_RpcWorker", _Stub)
    monkeypatch.setattr(routes, "_ForwardWatchdog", _Stub)
    monkeypatch.setattr(routes, "_serve_relayed_requests", lambda *args: None)
    app = FastAPI()
    routes._mount_route(app, types.SimpleNamespace(rpc_ipc_name="unused"), tmp_path, 1)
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


def test_the_relay_route_is_declared_admin_only(engine, tmp_path):
    from fastapi import FastAPI

    engine.levels.clear()
    relay._mount_relay_route(FastAPI(), tmp_path, "ipc://unused")
    assert engine.levels == {constants.ROUTE: ADMIN_FORCE}


def test_a_malformed_body_is_400(engine):
    answer = _post(engine.app, {"job": "../x", "restore": True})
    assert answer.status_code == 400
    assert "plain name" in answer.json()["error"]


def test_a_refusal_before_the_swap_is_409_and_safe_to_resume(engine, monkeypatch):
    # The pause-mode guard is the refusal a request meets before any
    # scheduler is sent anything; a mode that stops on_idle is refused.
    monkeypatch.setattr(routes, "COLLECTIVE_SWAP_PAUSE_MODE", "in_place")
    answer = _post(engine.app, {"job": "j", "stock_forward": True})
    assert answer.status_code == 409
    assert answer.json()["safe_to_resume"] is True
    assert "untrusted" not in answer.json()
    assert engine.tokenizer_manager.pauses == []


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
