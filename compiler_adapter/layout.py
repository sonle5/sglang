"""The launch layout of a resolved ServerArgs, read from SGLang's own state.

``launch_layout_of`` answers what a placer needs before boot: how many GPUs
the server takes, on how many nodes, in which disaggregation role, and the
parallel, KV and memory values a cost model reads. Every value is read from
SGLang (the resolving view, the published parallel context, the engine's own
per-node rank split, ``configure_kv_cache_dtype``); none is re-derived from
flag names. A value SGLang cannot answer raises ``LayoutUnavailable``.
"""

from __future__ import annotations

from . import compat

#: Read as resolved off ``resolving_view(server_args)``, under the same name.
RESOLVED_FIELDS = (
    "nnodes",
    "tp_size",
    "pp_size",
    "dp_size",
    "attn_dp_size",
    "attn_cp_size",
    "dcp_size",
    "ep_size",
    "moe_dense_tp_size",
    "kv_cache_dtype",
    "mem_fraction_static",
    "speculative_algorithm",
    "speculative_draft_model_path",
    "disable_cuda_graph",
    "disable_decode_cuda_graph",
    "model_path",
    "json_model_override_args",
    "enable_dp_lm_head",
    "enable_dp_attention_local_control_broadcast",
)

#: Every key ``launch_layout_of`` returns.
KEYS = (
    "world_size",
    "gpus_per_node",
    "disaggregation_mode",
    *RESOLVED_FIELDS,
    "kv_bytes_per_element",
    "sources",
)


class LayoutUnavailable(RuntimeError):
    """SGLang's state does not answer a layout value for this ServerArgs."""


def launch_layout_of(server_args) -> dict:
    """The launch layout of ``server_args``, which ``prepare_server_args``,
    ``resolve_once`` and ``check_server_args`` have already run on.

    ``world_size`` counts every rank, DP replicas included. ``gpus_per_node``
    is what the engine spawns on each node. ``kv_bytes_per_element`` is
    ``None`` for ``kv_cache_dtype`` "auto", which SGLang resolves from the
    model dtype or the quant config's FP8 at load; this function does not
    read the quant config. The result is plain JSON.
    """
    (
        resolving_view,
        model_config_of,
        create_context,
        use_context,
        get_exec,
        calculate_rank_ranges,
    ) = compat.launch_layout()
    view = resolving_view(server_args)
    layout = {name: getattr(view, name) for name in RESOLVED_FIELDS}
    sources = {name: "sglang resolving_view" for name in RESOLVED_FIELDS}

    mode = view.disaggregation_mode
    layout["disaggregation_mode"] = None if mode == "null" else mode
    sources["disaggregation_mode"] = "sglang resolving_view ('null' is None)"

    # The engine publishes as the tokenizer before it spawns schedulers.
    context = create_context(server_args, role="tokenizer")
    parallel = context.parallel
    with use_context(context):
        if get_exec().moe.is_ep_offset_joiner:
            raise LayoutUnavailable(
                "an elastic EP offset joiner spawns its ranks from the DP "
                "controller's own span, not the engine's per-node split; "
                "launch_layout_of does not answer its layout"
            )
        # The DP controller launches one tp*pp group per DP rank, unless
        # attention DP shards one group (launch_dp_schedulers).
        replicas = 1 if parallel.attn_dp_enabled else parallel.num_dp_ranks
        per_node = set()
        for node_rank in range(parallel.nnodes):
            pp_ranks, tp_ranks, _, _ = calculate_rank_ranges(node_rank)
            per_node.add(len(pp_ranks) * len(tp_ranks) * replicas)
    world_size = parallel.launch_world_size * replicas
    if len(per_node) != 1 or per_node.pop() * parallel.nnodes != world_size:
        raise LayoutUnavailable(
            f"SGLang's per-node rank split does not tile world size "
            f"{world_size} over {parallel.nnodes} node(s)"
        )
    layout["world_size"] = world_size
    layout["gpus_per_node"] = world_size // parallel.nnodes
    sources["world_size"] = "sglang parallel.launch_world_size x " + (
        "1 (attention DP)"
        if parallel.attn_dp_enabled
        else "parallel.num_dp_ranks (DP replicas)"
    )
    sources["gpus_per_node"] = (
        "sglang entrypoints.engine._calculate_rank_ranges per node x DP replicas"
    )

    if view.kv_cache_dtype == "auto":
        layout["kv_bytes_per_element"] = None
        sources["kv_bytes_per_element"] = (
            "null: kv_cache_dtype auto is not read here (SGLang picks the "
            "model dtype or the quant config's FP8); the deployment states "
            "the width"
        )
    else:
        width, label = _kv_bytes(view, model_config_of(server_args).dtype)
        layout["kv_bytes_per_element"] = width
        sources["kv_bytes_per_element"] = label

    layout["sources"] = sources
    return {key: layout[key] for key in KEYS}


def _kv_bytes(view, model_dtype) -> tuple[float, str]:
    """SGLang's KV storage dtype for ``view.kv_cache_dtype`` and its bytes
    per element; SGLang stores ``float4_e2m1fn_x2`` two values per byte."""
    torch = compat.torch()
    configure_kv_cache_dtype = compat.kv_cache_dtype()
    _, dtype = configure_kv_cache_dtype(
        server_args_kv_cache_dtype=view.kv_cache_dtype,
        quant_config=None,
        model_dtype=model_dtype,
        is_draft_worker=False,
        is_dflash=False,
        speculative_draft_attention_backend="",
    )
    label = f"sglang configure_kv_cache_dtype -> {dtype}"
    if dtype == getattr(torch, "float4_e2m1fn_x2", None):
        return 0.5, label + " (two values per byte)"
    return dtype.itemsize, label
