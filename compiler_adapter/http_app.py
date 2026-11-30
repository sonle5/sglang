"""The ASGI app a multi-tokenizer HTTP worker serves, with hooks loaded.

With ``--tokenizer-worker-num > 1`` SGLang does not serve the live ``app``
object. ``_setup_and_run_http_server`` hands the server the *import string* in
``SGLANG_HTTP_SERVER_APP_PATH`` (default
``sglang.srt.entrypoints.http_server:app``) and asks for one worker per
tokenizer, and uvicorn's supervisor spawns those workers through
``multiprocessing.get_context("spawn")``. Each worker is therefore a fresh
interpreter that re-imports the app module -- as the image's own comment on
that branch puts it, "Child processes re-import the app".

``load_plugins()`` is called from ``sglang.launch_server``'s ``__main__``, the
engine, the scheduler, the DP controller and the detokenizer. It is never
called from a spawned HTTP worker, and uvicorn knows nothing about it. So in
the process that actually serves traffic no plugin is loaded, no hook is
registered, ``TokenizerManager.__init__`` runs unhooked, and nothing mounts the
control route: the reload request 404s while every other rank looks healthy.
That is the Gamma r14b/r15 failure, and it costs a full DP2/TP2 speculative boot.

Serving this module instead loads the plugins *first*, in the worker that
serves, so the engine-control hook is registered there and mounts the route on
the very ``app`` object that worker will serve. Every worker imports this
module, so the route can never exist in only one of them.
"""

from __future__ import annotations

from . import compat

# Before the app is imported: ``apply_hooks()`` patches
# ``TokenizerManager.__init__``, which the app's lifespan calls to build this
# worker's tokenizer. Loading after the import would still patch the class,
# but keeping it first means no app module can observe a half-hooked engine.
compat.load_plugins()()

app = compat.http_app()

__all__ = ["app"]
