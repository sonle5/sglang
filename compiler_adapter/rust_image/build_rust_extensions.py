"""Build every Rust extension in MODULES from the image's rust/ with
SGLang's own loader, and install it as the bundled module of its package
(python build_rust_extensions.py).

``SGLANG_RUST_BUILD_MODE=force`` makes the loader run its ``cargo build
--release --locked`` (srt/rust_extensions/loader.py) into
``SGLANG_CACHE_DIR``; the artifact is then copied to where
``importlib.import_module(MODULE)`` finds it, which the loader's bundled
path and the TreeCore selector's ``find_spec`` both read. A failed build
raises, which fails the image build."""

import importlib
import importlib.util
import os
import shlex
import shutil
import tomllib
from pathlib import Path

#: The python-module of every crate under the image's rust/ that declares
#: one ([package.metadata.sglang] in rust/*/Cargo.toml at fb3c2f27).
MODULES = [
    "sglang.srt.rust_extensions._multimodal",
    "sglang.srt.rust_extensions._server",
    "sglang.srt.rust_extensions._bench",
    "sglang.srt.mem_cache.rust_tree_core.mem_cache",
]
TREE_CORE = "sglang.srt.mem_cache.rust_tree_core.mem_cache"
#: What a Rust build runs; check_offline.py fails if an import spawns one.
#: Other spawns (rocminfo, hipconfig, git from the base's imports) are allowed.
BUILD_TOOLS = {"cargo", "rustc", "rustup"}


def runs_build_tool(args) -> bool:
    """Whether a subprocess argv (a list, or a shell string) starts a
    command in BUILD_TOOLS."""
    words = shlex.split(args) if isinstance(args, str) else [os.fspath(a) for a in args]
    return any(Path(word).name in BUILD_TOOLS for word in words)


def declared_modules(rust: Path) -> set[str]:
    """The python-module every rust/*/Cargo.toml declares
    ([package.metadata.sglang]), which MODULES must equal."""
    declared = set()
    for manifest in rust.glob("*/Cargo.toml"):
        package = tomllib.loads(manifest.read_text()).get("package", {})
        module = package.get("metadata", {}).get("sglang", {}).get("python-module")
        if module:
            declared.add(module)
    return declared


def build(module: str) -> Path:
    """Build ``module`` and copy it beside its package; returns the copy."""
    if module == TREE_CORE:
        # Links libtorch: extension.py passes torch_build_configuration's env.
        built = importlib.import_module(
            "sglang.srt.mem_cache.rust_tree_core.extension"
        ).bindings
    else:
        from sglang.srt.rust_extensions import load_rust_extension

        built = load_rust_extension(module)
    package, _, _ = module.rpartition(".")
    destination = (
        Path(importlib.util.find_spec(package).submodule_search_locations[0])
        / Path(built.__file__).name
    )
    shutil.copyfile(built.__file__, destination)
    return destination


if __name__ == "__main__":
    os.environ["SGLANG_RUST_BUILD_MODE"] = "force"
    # Every module is built from this commit's rust/: BASE is built from an
    # older SGLang commit, so anything it bundles may not match.
    for name in MODULES:
        print(f"{name}: {build(name)}")
