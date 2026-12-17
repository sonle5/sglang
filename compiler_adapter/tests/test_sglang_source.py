"""The adapter against the SGLang source it ships beside (this fork's python/).

compat.py and the hook targets name SGLang modules, classes and methods as
strings or lazy imports, so a rename upstream breaks nothing until a GPU
boot. These tests resolve every such name in the fork's own ``python/sglang``
source, by reading it, so a removed or moved symbol fails here on CPU. They
skip when the adapter is installed without the fork beside it.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import compiler_adapter
from compiler_adapter import constants, pause_vote, step_plugin

PACKAGE = Path(compiler_adapter.__file__).parent
PYTHON = PACKAGE.parent / "python"

pytestmark = pytest.mark.skipif(
    not (PYTHON / "sglang" / "srt").is_dir(),
    reason="no SGLang source beside compiler_adapter",
)


def _module_file(module: str) -> Path | None:
    """The module's source file; ``None`` for a namespace package."""
    path = PYTHON.joinpath(*module.split("."))
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    if path.is_dir():
        return None
    raise AssertionError(f"{module} is not in {PYTHON}")


def _names(body) -> dict[str, ast.AST]:
    """What a module or class body defines or imports, by name.

    A definition wins over a later rebinding: server_args.py defines
    ``class ServerArgs`` and then rebinds the name to a msgspec struct built
    from the class's own namespace, so the class body is what to read.
    """
    names = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            ):
                if isinstance(target, ast.Name):
                    names.setdefault(target.id, node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.setdefault((alias.asname or alias.name).split(".")[0], node)
    return names


def _defined(module: str, qualname: str) -> bool:
    """Whether ``module`` defines ``qualname`` (``name`` or ``Class.attr``),
    or ``module.name`` is a submodule."""
    *owners, attribute = qualname.split(".")
    source = _module_file(module)
    scope = [] if source is None else ast.parse(source.read_text()).body
    for owner in owners:
        node = _names(scope).get(owner)
        if not isinstance(node, ast.ClassDef):
            return False
        scope = node.body
    if attribute in _names(scope):
        return True
    if owners:
        return False
    try:
        _module_file(f"{module}.{attribute}")
    except AssertionError:
        return False
    return True


def _compat_imports() -> list[tuple[str, str]]:
    tree = ast.parse((PACKAGE / "compat.py").read_text())
    return [
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module.split(".")[0] == "sglang"
        for alias in node.names
    ]


def test_compat_imports_the_fork_from_sglang():
    # The list below is not empty by accident: a compat accessor that
    # stopped importing from sglang would drop out of the next test.
    assert ("sglang.srt.utils.auth", "AUTH_LEVELS") in _compat_imports()
    assert len(_compat_imports()) >= 15


@pytest.mark.parametrize("module, name", _compat_imports())
def test_every_compat_import_resolves_in_the_fork(module, name):
    assert _defined(module, name), f"{module} has no {name}"


# The attributes the adapter reads off the modules compat returns.
USED = [
    # The swap path: the route pauses, sends and continues through the
    # tokenizer manager; the hook waits for the launched forward; the
    # paused loop keeps publishing progress from its per-pass iteration
    # counter while SGLang's own pause_state says paused.
    (
        "sglang.srt.managers.tokenizer_control_mixin",
        "TokenizerControlMixin.collective_rpc",
    ),
    ("sglang.srt.managers.tokenizer_manager", "TokenizerManager.pause_generation"),
    ("sglang.srt.managers.tokenizer_manager", "TokenizerManager.continue_generation"),
    (
        "sglang.srt.managers.tokenizer_manager",
        "TokenizerManager.auto_create_handle_loop",
    ),
    ("sglang.srt.managers.scheduler", "Scheduler.wait_for_launched_forward"),
    ("sglang.srt.managers.scheduler", "Scheduler.increment_scheduler_iterations"),
    (
        "sglang.srt.managers.scheduler_components.pause_state",
        "PauseState.paused",
    ),
    (
        "sglang.srt.model_executor.model_runner_components.cuda_graph_setup",
        "drop_elastic_cuda_graph_state",
    ),
    (
        "sglang.srt.model_executor.model_runner_components.cuda_graph_setup",
        "refresh_deep_gemm_layout_memory_budget",
    ),
    ("sglang.srt.model_executor.runner_utils.pool", "get_global_graph_memory_pool"),
    ("sglang.srt.model_executor.runner_utils.pool", "set_global_graph_memory_pool"),
    ("sglang.srt.plugins.hook_registry", "HookType.BEFORE"),
    ("sglang.srt.plugins.hook_registry", "HookType.AFTER"),
    ("sglang.srt.plugins.hook_registry", "HookType.AROUND"),
    ("sglang.srt.plugins.hook_registry", "HookRegistry.register"),
    ("sglang.srt.server_args", "ServerArgs.get_tokenizer_worker_class"),
    # The published world engine control counts ranks from, never re-derives.
    ("sglang.srt.arg_groups.fields.parallel", "Parallel.launch_world_size"),
    ("sglang.srt.arg_groups.fields.parallel", "Parallel.launch_world_rank"),
    ("sglang.srt.arg_groups.fields.parallel", "Parallel.tp_group"),
    ("sglang.srt.arg_groups.fields.parallel", "Parallel.attn_tp_group"),
    ("sglang.srt.arg_groups.fields.parallel", "Parallel.world_group"),
    ("sglang.srt.arg_groups.fields.parallel", "Parallel.num_dp_ranks"),
    ("sglang.srt.arg_groups.fields.parallel", "Parallel.dp_rank"),
    # The pause vote reads what a rank holds and the gathered rows.
    (
        "sglang.srt.managers.scheduler_components.pause_state",
        "PauseState.holds_inputs",
    ),
    (
        "sglang.srt.managers.scheduler_components.dp_attn",
        "MLPSyncBatchInfo.tp0_info_cpu",
    ),
]


@pytest.mark.parametrize("module, qualname", USED)
def test_every_attribute_the_adapter_reads_resolves(module, qualname):
    assert _defined(module, qualname), f"{module} has no {qualname}"


HOOK_TARGETS = [
    constants._INIT_ALL_CUDA_GRAPHS_TARGET,
    constants._SCHEDULER_INIT_TARGET,
    constants._HANDLE_RPC_TARGET,
    constants._HTTP_SETUP_TARGET,
    constants._TOKENIZER_WORKER_INIT_TARGET,
    constants._SET_GPU_PROC_AFFINITY_TARGET,
    step_plugin._STEP_TARGET,
    step_plugin._RESULT_TARGET,
    pause_vote._TAKE_INPUTS_TARGET,
    pause_vote._MAY_LAUNCH_TARGET,
    pause_vote._INIT_DP_ATTN_TARGET,
    pause_vote._PREPARE_TARGET,
    pause_vote._LOCAL_ROW_TARGET,
    pause_vote._FALLBACK_ROW_TARGET,
    pause_vote._ALL_GATHER_TARGET,
]


@pytest.mark.parametrize("target", HOOK_TARGETS)
def test_every_hook_target_resolves_in_the_fork(target):
    parts = target.split(".")
    for split in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:split])
        try:
            if _module_file(module) is None:
                continue
        except AssertionError:
            continue
        assert _defined(module, ".".join(parts[split:])), target
        return
    raise AssertionError(f"no module of {target} is in {PYTHON}")


def test_sglang_reads_no_mlp_sync_column_the_pause_vote_takes():
    # pause_vote inserts its column before a row's last, which SGLang reads
    # as the last ([:, -1]); a column it read by a positive index at or past
    # that place would read the vote, or the column the vote moved.
    source = _module_file("sglang.srt.managers.scheduler_components.dp_attn")
    tree = ast.parse(source.read_text())
    builders = _names(_names(tree.body)["MLPSyncBatchInfo"].body)
    widths = {
        len(row.elts)
        for name in ("_get_local_tensor", "_get_fallback_tensor")
        for row in ast.walk(builders[name])
        if isinstance(row, ast.List)
    }
    (width,) = widths
    read = [
        node.slice.elts[-1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Tuple)
        and isinstance(node.slice.elts[-1], ast.Constant)
        and type(node.slice.elts[-1].value) is int
    ]
    assert read and max(read) < width + pause_vote.VOTE_COLUMN + 1, (width, read)


def _first_calls(function: ast.FunctionDef) -> dict[str, int]:
    """The first line on which ``function`` calls each plain name."""
    lines = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            lines[node.func.id] = min(lines.get(node.func.id, node.lineno), node.lineno)
    return lines


def test_the_affinity_call_runs_after_the_hooks_apply_and_before_the_model():
    # The affinity hook places a rank only if SGLang applies the plugins'
    # hooks before its scheduler process calls set_gpu_proc_affinity, and
    # that call comes before the Scheduler, which loads the model.
    tree = ast.parse(_module_file("sglang.srt.managers.scheduler").read_text())
    functions = _names(tree.body)
    run = _first_calls(functions["run_scheduler_process"])
    assert run["load_plugins"] < run["configure_scheduler_process"] < run["Scheduler"]
    assert "set_gpu_proc_affinity" in _first_calls(
        functions["configure_scheduler_process"]
    )


def test_the_worker_hook_names_the_class_the_fork_builds():
    # ServerArgs.get_tokenizer_worker_class picks the class the HTTP worker
    # instantiates; the hook has to sit on that class's __init__.
    tree = ast.parse(_module_file("sglang.srt.server_args").read_text())
    server_args = _names(tree.body)["ServerArgs"]
    method = _names(server_args.body)["get_tokenizer_worker_class"]
    imported = {
        f"{node.module}.{alias.name}"
        for node in ast.walk(method)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    (returned,) = [
        node.value.id for node in ast.walk(method) if isinstance(node, ast.Return)
    ]
    (worker_class,) = [name for name in imported if name.endswith("." + returned)]
    assert constants._TOKENIZER_WORKER_INIT_TARGET == (worker_class + ".__init__")


# The fork's own auth middleware, imported from its source, against the
# route as the adapter declares it. Run in a subprocess so the real SGLang
# modules never meet the stubs the other tests put in sys.modules.
AUTH_CHECK = """
from fastapi import FastAPI
from fastapi.testclient import TestClient

from compiler_adapter import compat
from compiler_adapter.constants import ROUTE
from sglang.srt.utils.auth import add_api_key_middleware

def status(admin_api_key, header):
    app = FastAPI()
    add_api_key_middleware(app, get_keys=lambda: ("user", admin_api_key))
    compat.require_admin(ROUTE)
    app.post(ROUTE)(lambda: {})
    headers = {"Authorization": header} if header else {}
    return TestClient(app).post(ROUTE, headers=headers).status_code

print(status(None, "Bearer user"), status("admin", "Bearer user"),
      status("admin", None), status("admin", "Bearer admin"))
"""


def test_the_forks_middleware_holds_the_route_to_the_admin_key():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(PYTHON), str(PACKAGE.parent)])
    )
    done = subprocess.run(
        [sys.executable, "-c", AUTH_CHECK],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if (
        done.returncode
        and "ModuleNotFoundError" in done.stderr
        and ("No module named 'sglang" not in done.stderr)
    ):
        pytest.skip(
            "SGLang's import dependencies are not installed: "
            + done.stderr.strip().splitlines()[-1]
        )
    assert done.returncode == 0, done.stderr
    # 403 without an admin key even with the API key; 401 for the API key
    # or no key; 200 only with the admin key.
    assert done.stdout.split() == ["403", "401", "401", "200"]
