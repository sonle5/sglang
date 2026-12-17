"""launch_layout_of against the SGLang source it ships beside.

Each case resolves an argv through SGLang's own ``prepare_server_args``,
``resolve_once`` and ``check_server_args`` on CPU, in a subprocess, with a
small local Llama config as the model. The device is reported as an
192 GB CUDA GPU so resolution does not read the host. The tests skip when
the fork's ``python/`` is not beside the adapter or SGLang's import
dependencies are not installed.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import compiler_adapter
from compiler_adapter import layout

PACKAGE = Path(compiler_adapter.__file__).parent
PYTHON = PACKAGE.parent / "python"

pytestmark = pytest.mark.skipif(
    not (PYTHON / "sglang" / "srt").is_dir(),
    reason="no SGLang source beside compiler_adapter",
)

LLAMA = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 1024,
    "intermediate_size": 2816,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_hidden_layers": 8,
    "vocab_size": 32000,
    "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
}

RESOLVE = """
import json, sys
from unittest.mock import patch
# Imported first: patch() reports a module that fails to import as missing,
# not as the ModuleNotFoundError that makes the test skip.
import sglang.srt.arg_groups.memory_hook, sglang.srt.arg_groups.serving_hook
patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda").start()
patch("sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
      return_value=192 * 1024).start()
from sglang.srt.runtime_context import override_platform
override_platform(is_cuda=True, is_hip=False, is_mps=False).__enter__()
from sglang.srt.server_args import prepare_server_args
from compiler_adapter.layout import LayoutUnavailable, launch_layout_of
args = prepare_server_args(sys.argv[1:])
args.resolve_once()
args.check_server_args()
try:
    print(json.dumps(launch_layout_of(args)))
except LayoutUnavailable as error:
    print(json.dumps({"unavailable": str(error)}))
"""

MULTI_NODE = ["--nnodes", "2", "--dist-init-addr", "10.0.0.1:5000"]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("llama")
    (path / "config.json").write_text(json.dumps(LLAMA))
    return path


def _layout(model, *argv):
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(PYTHON), str(PACKAGE.parent)])
    )
    done = subprocess.run(
        [sys.executable, "-c", RESOLVE, "--model-path", str(model), *argv],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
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
    return json.loads(done.stdout.strip().splitlines()[-1])


def _sizes(result):
    return {
        key: result[key]
        for key in (
            "world_size",
            "nnodes",
            "gpus_per_node",
            "tp_size",
            "pp_size",
            "dp_size",
            "attn_dp_size",
            "ep_size",
            "disaggregation_mode",
        )
    }


@pytest.mark.parametrize(
    "argv, expected",
    [
        (
            ["--tp-size", "2"],
            dict(
                world_size=2,
                nnodes=1,
                gpus_per_node=2,
                tp_size=2,
                pp_size=1,
                dp_size=1,
                attn_dp_size=1,
                ep_size=1,
                disaggregation_mode=None,
            ),
        ),
        (
            # Attention DP shards one TP group: no extra ranks.
            ["--tp-size", "8", "--attn-dp-size", "8"],
            dict(
                world_size=8,
                nnodes=1,
                gpus_per_node=8,
                tp_size=8,
                pp_size=1,
                dp_size=1,
                attn_dp_size=8,
                ep_size=1,
                disaggregation_mode=None,
            ),
        ),
        (
            # DP replicas each launch their own TP group.
            ["--tp-size", "2", "--dp-size", "2"],
            dict(
                world_size=4,
                nnodes=1,
                gpus_per_node=4,
                tp_size=2,
                pp_size=1,
                dp_size=2,
                attn_dp_size=1,
                ep_size=1,
                disaggregation_mode=None,
            ),
        ),
        (
            ["--tp-size", "8", "--ep-size", "8"],
            dict(
                world_size=8,
                nnodes=1,
                gpus_per_node=8,
                tp_size=8,
                pp_size=1,
                dp_size=1,
                attn_dp_size=1,
                ep_size=8,
                disaggregation_mode=None,
            ),
        ),
        (
            ["--tp-size", "2", "--pp-size", "2"],
            dict(
                world_size=4,
                nnodes=1,
                gpus_per_node=4,
                tp_size=2,
                pp_size=2,
                dp_size=1,
                attn_dp_size=1,
                ep_size=1,
                disaggregation_mode=None,
            ),
        ),
        (
            ["--tp-size", "8", "--node-rank", "0", *MULTI_NODE],
            dict(
                world_size=8,
                nnodes=2,
                gpus_per_node=4,
                tp_size=8,
                pp_size=1,
                dp_size=1,
                attn_dp_size=1,
                ep_size=1,
                disaggregation_mode=None,
            ),
        ),
        (
            # Any node rank reads the same layout.
            ["--tp-size", "2", "--pp-size", "4", "--node-rank", "1", *MULTI_NODE],
            dict(
                world_size=8,
                nnodes=2,
                gpus_per_node=4,
                tp_size=2,
                pp_size=4,
                dp_size=1,
                attn_dp_size=1,
                ep_size=1,
                disaggregation_mode=None,
            ),
        ),
        (
            ["--tp-size", "4", "--disaggregation-mode", "prefill"],
            dict(
                world_size=4,
                nnodes=1,
                gpus_per_node=4,
                tp_size=4,
                pp_size=1,
                dp_size=1,
                attn_dp_size=1,
                ep_size=1,
                disaggregation_mode="prefill",
            ),
        ),
        (
            ["--tp-size", "4", "--disaggregation-mode", "decode"],
            dict(
                world_size=4,
                nnodes=1,
                gpus_per_node=4,
                tp_size=4,
                pp_size=1,
                dp_size=1,
                attn_dp_size=1,
                ep_size=1,
                disaggregation_mode="decode",
            ),
        ),
    ],
    ids=[
        "unified",
        "attn-dp",
        "dp-replicas",
        "ep",
        "pp",
        "multi-node",
        "multi-node-pp-rank1",
        "pd-prefill",
        "pd-decode",
    ],
)
def test_layout_reads_sglangs_resolved_placement(model, argv, expected):
    result = _layout(model, *argv)
    assert list(result) == list(layout.KEYS)
    assert _sizes(result) == expected
    assert set(result["sources"]) == set(layout.KEYS) - {"sources"}
    assert result["model_path"] == str(model)
    assert result["kv_cache_dtype"] == "auto"
    assert result["kv_bytes_per_element"] is None
    assert "auto" in result["sources"]["kv_bytes_per_element"]
    # Fields SGLang resolves, not the flag defaults.
    assert 0 < result["mem_fraction_static"] < 1
    json.dumps(result)


@pytest.mark.parametrize(
    "dtype, width", [("fp8_e4m3", 1), ("bf16", 2), ("fp4_mx_block16", 0.5)]
)
def test_kv_bytes_come_from_configure_kv_cache_dtype(model, dtype, width):
    result = _layout(model, "--tp-size", "2", "--kv-cache-dtype", dtype)
    assert result["kv_cache_dtype"] == dtype
    assert result["kv_bytes_per_element"] == width
    assert "configure_kv_cache_dtype" in result["sources"]["kv_bytes_per_element"]


def test_an_offset_joiner_is_unavailable_not_guessed(model):
    result = _layout(
        model,
        "--tp-size",
        "4",
        "--ep-size",
        "4",
        "--moe-dense-tp-size",
        "1",
        "--enable-dp-lm-head",
        "--moe-a2a-backend",
        "nixl",
        "--elastic-ep-backend",
        "mooncake",
        "--max-ep-size",
        "8",
        "--elastic-ep-initial-size",
        "4",
        "--elastic-ep-join-mode",
        "scale",
        "--elastic-ep-join-rank-offset",
        "4",
        "--node-rank",
        "1",
        "--dist-init-addr",
        "10.0.0.1:5000",
    )
    assert "offset joiner" in result.get("unavailable", ""), result
