"""The setup image builds every Rust extension this fork's rust/ declares.

rust_image/check_offline.py fails the image build when MODULES and the
crates' python-module entries differ; this catches the same drift on CPU,
before a build. Skips when the adapter is installed without the fork beside
it.
"""

import importlib.util
from pathlib import Path

import pytest

import compiler_adapter

PACKAGE = Path(compiler_adapter.__file__).parent
RUST = PACKAGE.parent / "rust"

pytestmark = pytest.mark.skipif(
    not RUST.is_dir(), reason="no rust/ beside compiler_adapter"
)


def _build_script():
    spec = importlib.util.spec_from_file_location(
        "build_rust_extensions", PACKAGE / "rust_image" / "build_rust_extensions.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_modules_are_every_declared_python_module():
    script = _build_script()
    assert set(script.MODULES) == script.declared_modules(RUST)
    assert script.TREE_CORE in script.MODULES


def test_a_new_crate_s_module_is_declared(tmp_path):
    crate = tmp_path / "sglang-new"
    crate.mkdir()
    (crate / "Cargo.toml").write_text(
        '[package.metadata.sglang]\npython-module = "sglang.srt.x._new"\n'
    )
    assert _build_script().declared_modules(tmp_path) == {"sglang.srt.x._new"}


def test_only_build_tool_spawns_fail_the_offline_check():
    # The 8879d120 image build: importing sglang on the base runs these.
    runs_build_tool = _build_script().runs_build_tool
    for allowed in (
        ["/opt/venv/bin/hipconfig", "--version"],
        ["/opt/venv/bin/rocminfo"],
        ["git", "rev-parse", "--short", "HEAD"],
        "rocminfo | grep 'gfx' -A 100",
    ):
        assert not runs_build_tool(allowed)
    for build in (
        ["cargo", "build", "--release", "--locked"],
        [Path("/opt/rust-1.92.0/bin/rustc"), "-vV"],
        "rustup run stable cargo --version",
    ):
        assert runs_build_tool(build)
