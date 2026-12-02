"""Run in the derived image (the image build runs it last; ops run it with
no network before a boot): each Rust extension in MODULES imports as
bundled under SGLANG_RUST_BUILD_MODE=never, the TreeCore selector resolves
to rust, neither runs cargo, rustc or rustup (other subprocesses, such as
the base's rocminfo and git probes, are listed but allowed), and MODULES
is every python-module the
image's rust/*/Cargo.toml declares. Prints one JSON line; exits 1 on
any miss."""

import json
import os
import subprocess
import sys
from pathlib import Path

from build_rust_extensions import MODULES, TREE_CORE, declared_modules, runs_build_tool

os.environ["SGLANG_RUST_BUILD_MODE"] = "never"
spawned = []
_run, _popen = subprocess.run, subprocess.Popen
subprocess.run = lambda *a, **k: spawned.append(a[0]) or _run(*a, **k)


class _Popen(_popen):
    def __init__(self, args, *rest, **kwargs):
        spawned.append(args)
        super().__init__(args, *rest, **kwargs)


subprocess.Popen = _Popen

import sglang
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.unified_cache import tree_core_registry
from sglang.srt.rust_extensions import load_rust_extension

# python/sglang/__init__.py -> the checkout's rust/, which the image built.
declared = declared_modules(Path(sglang.__file__).parents[2] / "rust")

# The selector runs before any import of the TreeCore module, as in a boot.
params = CacheInitParams.__new__(CacheInitParams)
for name, value in {
    "enable_session_radix_cache": False,
    "tree_slots": None,
    "component_registry_override": None,
    "token_to_kv_pool_allocator": None,
    "tree_core_backend": None,
}.items():
    object.__setattr__(params, name, value)
reason = tree_core_registry._rust_fallback_reason(params)
backend = tree_core_registry.select_tree_core_backend(params)
loaded = {}
for module in MODULES:
    if module == TREE_CORE:
        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        loaded[module] = bindings.__file__
    else:
        loaded[module] = load_rust_extension(module).__file__
result = {
    "fallback_reason": reason,
    "backend": backend,
    "loaded": loaded,
    "subprocesses": [str(argv) for argv in spawned],
    "builds": [str(argv) for argv in spawned if runs_build_tool(argv)],
    "undeclared": sorted(set(MODULES) ^ declared),
}
print(json.dumps(result))
sys.exit(
    0
    if reason is None
    and backend == "rust"
    and not result["builds"]
    and not result["undeclared"]
    else 1
)
