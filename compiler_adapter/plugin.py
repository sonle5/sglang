"""The ``sglang.srt.plugins`` entry point that installs the hooks."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

from . import compat
from .channel import _announce_control_identity, _control_rank_matches
from .constants import (
    _HTTP_SETUP_TARGET,
    _INIT_ALL_CUDA_GRAPHS_TARGET,
    _SCHEDULER_INIT_TARGET,
    _TOKENIZER_WORKER_INIT_TARGET,
    BANKED_ENV,
    LAST_RPC_SCHEMA,
    MODULES_ENV,
    OUTPUT_DIR_ENV,
    RPC_METHOD,
    SCHEDULER_CONTINUE_RPC_METHOD,
    SCHEDULER_PAUSE_MODE,
    SCHEDULER_PAUSE_RPC_METHOD,
)
from .forward import _around_init_all_cuda_graphs
from .hot_reload import hot_reload
from .progress import install_forward_progress_writer
from .records import _write_record
from .relay import (
    resolve_tokenizer_worker_target,
    route_multi_tokenizer_workers_through_the_plugin_loader,
)
from .routes import _mount_route
from .topology import (
    _control_rpc_fanout,
    dp_leader_rank,
    engine_topology,
    global_dp_size,
    global_rank_count,
)

_installed = False


def _allowed_prefixes() -> tuple[str, ...]:
    return tuple(
        name.strip()
        for name in os.environ.get(MODULES_ENV, "").split(",")
        if name.strip()
    )


def install() -> None:
    """``sglang.srt.plugins`` entry point; opt in with an output directory.

    A banked forward (``BANKED_ENV``) alone installs only the boot-capture
    hook that serves it, without the control route.
    """
    global _installed
    destination = os.environ.get(OUTPUT_DIR_ENV)
    if _installed or not (destination or os.environ.get(BANKED_ENV)):
        return

    HookRegistry, HookType = compat.hooks()

    if os.environ.get(BANKED_ENV):
        HookRegistry.register(
            _INIT_ALL_CUDA_GRAPHS_TARGET, _around_init_all_cuda_graphs, HookType.AROUND
        )
    if not destination:
        _installed = True
        return
    output_dir = Path(destination)
    allowed = _allowed_prefixes()

    def after_scheduler_init(result, scheduler, *args, **kwargs):
        dist = compat.torch_distributed()

        get_parallel, get_serving = compat.runtime_context()

        topology = engine_topology(
            scheduler,
            get_parallel(),
            tokenizer_workers=get_serving().tokenizer_worker_num,
        )
        parallel = get_parallel()
        world_group = getattr(scheduler, "world_group", None)
        group = (
            world_group.cpu_group if world_group is not None else scheduler.tp_cpu_group
        )
        rank = dist.get_rank(group=group)
        leader_count = global_dp_size(parallel)
        if leader_count < 1:
            raise RuntimeError("global dp_size must be positive for engine control")
        leader_rank = dp_leader_rank(parallel)
        tp_rank = int(getattr(parallel, "tp_rank", rank))
        attn_tp_rank = int(getattr(parallel, "attn_tp_rank", rank))

        def gather(value):
            values = [None] * dist.get_world_size(group=group)
            dist.all_gather_object(values, value, group=group)
            return values

        def bound(
            *,
            restore: bool = False,
            job: str,
            attempt: str,
            recapture_roles: str | None = None,
            forward: str | None = None,
            forward_sha256: str | None = None,
            stock_forward: bool = False,
            control_rank: int | None = None,
            control_ranks: list[int] | None = None,
        ):
            _control_rank_matches(control_rank, rank, control_ranks)
            _write_record(
                output_dir / "control" / "rpc" / f"rank-{rank}.json",
                {
                    "schema_version": LAST_RPC_SCHEMA,
                    "rank": rank,
                    "pid": os.getpid(),
                    "method": RPC_METHOD,
                    "job": job,
                    "attempt": attempt,
                    "monotonic_ns": time.monotonic_ns(),
                },
            )
            hot_reload(
                scheduler,
                job=job,
                attempt=attempt,
                output_dir=output_dir,
                allowed=allowed,
                rank=rank,
                gather=gather,
                stop_engine=lambda: os.kill(os.getppid(), signal.SIGQUIT),
                stop_pid=os.getppid(),
                forward=forward,
                forward_sha256=forward_sha256,
                stock_forward=stock_forward,
                restore=restore,
                recapture_roles=(
                    None
                    if recapture_roles is None
                    else tuple(json.loads(recapture_roles))
                ),
                leader_rank=leader_rank,
                leader_count=leader_count,
                tp_rank=tp_rank,
                attn_tp_rank=attn_tp_rank,
                topology=topology,
            )

        def pause_scheduler_for_swap(
            *,
            control_rank: int | None = None,
            control_ranks: list[int] | None = None,
        ):
            """Stop this scheduler at its next batch boundary."""
            PauseGenerationReqInput = compat.pause_request()

            _control_rank_matches(control_rank, rank, control_ranks)
            scheduler.pause_generation(
                PauseGenerationReqInput(mode=SCHEDULER_PAUSE_MODE)
            )

        def continue_scheduler_after_swap(
            *,
            control_rank: int | None = None,
            control_ranks: list[int] | None = None,
        ):
            """Resume this scheduler after the swap or a safe refusal."""
            ContinueGenerationReqInput = compat.continue_request()

            _control_rank_matches(control_rank, rank, control_ranks)
            scheduler.continue_generation(
                ContinueGenerationReqInput(torch_empty_cache=False)
            )

        setattr(scheduler, RPC_METHOD, bound)
        setattr(scheduler, SCHEDULER_PAUSE_RPC_METHOD, pause_scheduler_for_swap)
        setattr(scheduler, SCHEDULER_CONTINUE_RPC_METHOD, continue_scheduler_after_swap)

        # The watchdog reads this rank's counter from the file this writes,
        # instead of asking for it over a control RPC. Asking was the r22
        # deadlock: every control RPC ends in handle_rpc_request's barrier
        # across both DP leaders, so a probe that reached one leader left
        # it in a collective its peer never joined.
        install_forward_progress_writer(
            scheduler, output_dir=output_dir, rank=rank, pid=os.getpid()
        )
        # Announce last: the owner's ROUTER can only address a peer it has
        # heard from, and the methods above must exist before the first
        # addressed request can arrive.
        _announce_control_identity(scheduler, rank=rank)
        return None

    def after_tokenizer_worker_init(
        result, tokenizer_manager, server_args, port_args, *args, **kwargs
    ):
        app = compat.http_app()
        get_parallel, get_serving = compat.runtime_context()

        if get_serving().tokenizer_worker_num > 1:
            parallel = get_parallel()
            _mount_route(
                app,
                port_args,
                output_dir,
                global_rank_count(parallel),
                leaders=global_dp_size(parallel),
                tokenizers=get_serving().tokenizer_worker_num,
                control_fanout=_control_rpc_fanout(parallel),
            )
        return None

    def before_http_setup(*args, **kwargs):
        app = compat.http_app()
        get_parallel, get_serving = compat.runtime_context()

        port_args = args[3] if len(args) > 3 else kwargs["port_args"]
        if get_serving().tokenizer_worker_num > 1:
            # Refuse here, where it can be known. This process owns the
            # HTTP app, so the tokenizer worker module is importable and
            # the mount target either resolves or does not; the scheduler
            # never imports it and cannot answer. A tree with no
            # resolvable worker class would mount nothing and answer 404
            # to every reload after a full boot, so say so now.
            if resolve_tokenizer_worker_target() is None:
                raise RuntimeError(
                    f"{OUTPUT_DIR_ENV} is set with tokenizer_worker_num="
                    f"{get_serving().tokenizer_worker_num}, but this "
                    f"SGLang tree exposes no resolvable tokenizer worker "
                    f"class to mount the control route on "
                    f"({_TOKENIZER_WORKER_INIT_TARGET} does not resolve "
                    f"and ServerArgs.get_tokenizer_worker_class is "
                    f"unavailable); run one tokenizer worker or unset it"
                )
            # The workers that serve traffic are spawned, not forked, and
            # uvicorn never calls load_plugins(), so mounting on this app
            # would mount on a process that serves nothing. Point the server
            # at a module that loads the plugins in each serving worker.
            route_multi_tokenizer_workers_through_the_plugin_loader()
        else:
            parallel = get_parallel()
            _mount_route(
                app,
                port_args,
                output_dir,
                global_rank_count(parallel),
                leaders=global_dp_size(parallel),
                tokenizers=1,
                control_fanout=_control_rpc_fanout(parallel),
            )
        return None

    HookRegistry.register(_SCHEDULER_INIT_TARGET, after_scheduler_init, HookType.AFTER)
    HookRegistry.register(_HTTP_SETUP_TARGET, before_http_setup, HookType.BEFORE)
    # Hook the class this tree actually builds, where it is knowable.
    # install() runs in every process, including schedulers that never
    # import the tokenizer worker module, so an unresolved target here
    # means "not this process" rather than "not this tree" -- the
    # refusal belongs in before_http_setup, which owns the app.
    worker_target = resolve_tokenizer_worker_target()
    if worker_target is None:
        print(
            "nexusprof engine control: tokenizer worker class is not loaded "
            "in this process; skipping its init hook",
            file=sys.stderr,
            flush=True,
        )
    else:
        HookRegistry.register(
            worker_target,
            after_tokenizer_worker_init,
            HookType.AFTER,
        )
    _installed = True
