"""SGLang's adapter for nexus-compiler: hot reload, recapture and restore.

nexus-compiler reaches it only through the contract its
``nexus_compiler/engines/ADAPTER.md`` lists (``manifest.json`` names the
version); SGLang loads it through the ``sglang.srt.plugins`` entry points
``manifest.json`` and ``pyproject.toml`` name. Every SGLang import is in
:mod:`compiler_adapter.compat`. Moved from nexus-compiler's
``sglang_engine_control.py``, ``sglang_step_plugin.py`` and
``sglang_http_app.py`` (sonle5/nexus-compiler#405).
"""
