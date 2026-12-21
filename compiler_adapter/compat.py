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


def tp_all_gather():
    """A gather over SGLang's TP group, in rank order: one pipeline stage's
    ranks, every attention-DP shard included (sonle5/nexus-compiler#823)."""
    import torch.distributed as dist

    from sglang.srt.distributed.parallel_state import get_tp_group

    def gather(obj):
        group = get_tp_group()
        if group.world_size == 1:
            return [obj]
        gathered = [None] * group.world_size
        dist.all_gather_object(gathered, obj, group=group.cpu_group)
        return gathered

    return gather


def pause_request():
    from sglang.srt.managers.io_struct import PauseGenerationReqInput

    return PauseGenerationReqInput


def continue_request():
    from sglang.srt.managers.io_struct import ContinueGenerationReqInput

    return ContinueGenerationReqInput


def control_broadcast_local():
    """Whether each attention-DP group leader takes control requests on its own."""
    from sglang.srt.runtime_context import is_control_broadcast_local

    return is_control_broadcast_local


def skip_scheduler_all_gather():
    """Whether the scheduler's MLP-sync gather is skipped for a DP rank count."""
    from sglang.srt.managers.scheduler_components.dp_attn import (
        should_skip_scheduler_all_gather,
    )

    return should_skip_scheduler_all_gather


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


def launch_layout():
    from sglang.srt.arg_groups.model_override_base import (
        model_config_of,
        resolving_view,
    )
    from sglang.srt.entrypoints.engine import _calculate_rank_ranges
    from sglang.srt.runtime_context import create_context, get_exec, use_context

    return (
        resolving_view,
        model_config_of,
        create_context,
        use_context,
        get_exec,
        _calculate_rank_ranges,
    )


def kv_cache_dtype():
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

    return configure_kv_cache_dtype


def fastapi():
    """FastAPI's ``Body``, and SGLang's ``ORJSONResponse``, which renders with
    meteorjson where FastAPI's needs orjson, which SGLang no longer installs."""
    from fastapi import Body

    from sglang.srt.utils.json_response import ORJSONResponse

    return Body, ORJSONResponse


def torch():
    import torch

    return torch


def numa_bind_to_node():
    from sglang.srt.utils.numa_utils import numa_bind_to_node

    return numa_bind_to_node


def torch_distributed():
    import torch.distributed as dist

    return dist
