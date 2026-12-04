"""Every import compiler_adapter makes from SGLang and the engine's runtime.

Each accessor imports at call time, where the moved code imported inline,
so loading the adapter imports no SGLang module (the plugin loader may run
before the engine has imported them) and a CPU test that puts stubs in
``sys.modules`` is served those stubs. A new SGLang commit that moves one of
these names breaks here and nowhere else.
"""

from __future__ import annotations


def rpc_input():
    from sglang.srt.managers.io_struct import RpcReqInput

    return RpcReqInput


def rpc_output():
    from sglang.srt.managers.io_struct import RpcReqOutput

    return RpcReqOutput


def control_all_gather():
    """SGLang's gather over the groups a control request spans."""
    from sglang.srt.distributed.communication_op import (
        control_request_all_gather_object,
    )

    return control_request_all_gather_object


def pause_request():
    from sglang.srt.managers.io_struct import PauseGenerationReqInput

    return PauseGenerationReqInput


def continue_request():
    from sglang.srt.managers.io_struct import ContinueGenerationReqInput

    return ContinueGenerationReqInput


def cuda_graph_setup():
    from sglang.srt.model_executor.model_runner_components import (
        cuda_graph_setup,
    )

    return cuda_graph_setup


def graph_pool():
    from sglang.srt.model_executor.runner_utils import pool as graph_pool

    return graph_pool


def hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    return HookRegistry, HookType


def load_plugins():
    from sglang.srt.plugins import load_plugins

    return load_plugins


def runtime_context():
    from sglang.srt.runtime_context import get_parallel, get_serving

    return get_parallel, get_serving


def device_context():
    from sglang.srt.runtime_context import get_device, get_parallel

    return get_device, get_parallel


def http_app():
    from sglang.srt.entrypoints.http_server import app

    return app


def global_state():
    from sglang.srt.entrypoints.http_server import get_global_state

    return get_global_state


def require_admin(path):
    """Declare ``path`` ADMIN_FORCE in SGLang's route auth table.

    SGLang's API-key middleware reads ``AUTH_LEVELS`` on every request, and
    a route it does not declare is NORMAL, so the route is declared before
    it is mounted. Without an admin key it then answers 403.
    """
    from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel

    AUTH_LEVELS[path] = AuthLevel.ADMIN_FORCE


def fastapi():
    from fastapi import Body
    from fastapi.responses import ORJSONResponse

    return Body, ORJSONResponse


def torch():
    import torch

    return torch


def torch_distributed():
    import torch.distributed as dist

    return dist
