"""The control route must exist in the process that answers traffic.

Gamma 2026-11-06, twice (r14b and r15): a DP2/TP2 engine booted to READY and
then answered ``POST /nexusprof/hot_reload`` (now ``/compiler/hot_reload``) with 404, costing a full boot
each time. The plugin was loaded -- the run's preflight recorded it, and the
sibling step plugin wrote sidecars for both schedulers -- so discovery was
not the problem.

The problem is which process serves. With ``tokenizer_worker_num > 1``,
``_setup_and_run_http_server`` does not serve the live ``app`` object: it
passes the server the import string in ``SGLANG_HTTP_SERVER_APP_PATH`` with
``workers=tokenizer_worker_num``, and uvicorn's supervisor spawns each worker
through ``multiprocessing.get_context("spawn")`` -- a fresh interpreter that
re-imports the app module. ``load_plugins()`` runs in the launcher, the
engine, the scheduler, the DP controller and the detokenizer, and never in a
spawned HTTP worker. So the serving process registers no hook and mounts no
route, while every scheduler looks correctly hooked.

These tests pin the mechanism without a GPU. The end-to-end proof (spawn a
worker, import the app path the way uvicorn does, assert on the mounted
routes) needs a device, because importing SGLang's app reaches
``is_fp8_fnuz()`` -> ``torch.cuda.get_device_properties(0)`` at module scope;
it lives with the A2 experiment that runs on the exact image.
"""

import os

import pytest

from compiler_adapter import constants, errors, relay

DEFAULT = "sglang.srt.entrypoints.http_server:app"
LOADER = "compiler_adapter.http_app:app"


def test_the_engines_default_app_path_is_redirected(monkeypatch):
    monkeypatch.setenv(constants.HTTP_APP_PATH_ENV, DEFAULT)

    chosen = relay.route_multi_tokenizer_workers_through_the_plugin_loader()

    assert chosen == LOADER
    assert os.environ[constants.HTTP_APP_PATH_ENV] == LOADER


def test_an_unset_app_path_is_redirected(monkeypatch):
    monkeypatch.delenv(constants.HTTP_APP_PATH_ENV, raising=False)

    assert relay.route_multi_tokenizer_workers_through_the_plugin_loader() == LOADER


def test_redirecting_twice_is_stable(monkeypatch):
    monkeypatch.delenv(constants.HTTP_APP_PATH_ENV, raising=False)

    once = relay.route_multi_tokenizer_workers_through_the_plugin_loader()
    twice = relay.route_multi_tokenizer_workers_through_the_plugin_loader()

    assert once == twice == LOADER


def test_a_foreign_app_path_is_refused_not_overwritten(monkeypatch):
    # Someone else's wrapper app may exist for reasons we cannot see here.
    # Replacing it silently would be a worse failure than refusing.
    monkeypatch.setenv(constants.HTTP_APP_PATH_ENV, "someone.else:app")

    with pytest.raises(errors.Refused) as refusal:
        relay.route_multi_tokenizer_workers_through_the_plugin_loader()

    assert constants.HTTP_APP_PATH_ENV in str(refusal.value)
    assert os.environ[constants.HTTP_APP_PATH_ENV] == "someone.else:app"


def test_the_loader_module_loads_plugins_before_importing_the_app():
    # Order matters: apply_hooks() patches TokenizerManager.__init__, which the
    # app's lifespan calls to build that worker's tokenizer. Reading the
    # source rather than importing it, because the import needs a GPU.
    import ast
    import pathlib

    import compiler_adapter

    module = pathlib.Path(compiler_adapter.__file__).parent / "http_app.py"
    tree = ast.parse(module.read_text())
    seen = {}
    for node in ast.walk(tree):
        # The engine imports go through compat: compat.load_plugins()() and
        # compat.http_app(), which imports http_server's app.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "compat"
        ):
            if node.func.attr == "http_app":
                seen["import_app"] = node.lineno
            if node.func.attr == "load_plugins":
                seen["load_plugins"] = node.lineno

    assert set(seen) == {"load_plugins", "import_app"}
    assert seen["load_plugins"] < seen["import_app"], seen


def test_the_worker_hook_is_registered_so_the_route_mounts_in_the_worker():
    # The redirect only decides what the workers serve. Without a hook that
    # fires inside the worker, the app it imports still has no route.
    assert constants._TOKENIZER_WORKER_INIT_TARGET.endswith("TokenizerManager.__init__")
