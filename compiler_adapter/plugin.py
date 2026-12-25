"""The ``sglang.srt.plugins`` entry point that installs the hooks."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

from . import compat, pause_vote, text_replay
from .affinity import around_set_gpu_proc_affinity
from .attach import mount_attach_route, start_attach_poller
from .constants import (
    _HANDLE_RPC_TARGET,
    _HTTP_SETUP_TARGET,
    _INIT_ALL_CUDA_GRAPHS_TARGET,
    _SCHEDULER_INIT_TARGET,
    _SET_GPU_PROC_AFFINITY_TARGET,
    _TOKENIZER_WORKER_INIT_TARGET,
    BANKED_ENV,
    LAST_RPC_SCHEMA,
    MODULES_ENV,
    OUTPUT_DIR_ENV,
    RPC_METHOD,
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
    _published,
    check_world,
    dp_leader_rank,
    engine_topology,
    global_dp_size,
    global_rank,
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
    """``sglang.srt.plugins`` entry point.

    Every boot binds each rank to its GPU's CPU socket (``affinity``) and
    has attention-DP groups pause at the same step (``pause_vote``), with
    or without either variable below: a published launch runs placed, and
    pauses, as the controlled ones do. Engine control is opted into with an
    output directory; a banked forward (``BANKED_ENV``) alone installs only
    the boot-capture hook that serves it, without the control route.
    """
    global _installed
    if _installed:
        return
    HookRegistry, HookType = compat.hooks()
    HookRegistry.register(
        _SET_GPU_PROC_AFFINITY_TARGET, around_set_gpu_proc_affinity, HookType.AROUND
    )
    pause_vote.install(HookRegistry, HookType)
    destination = os.environ.get(OUTPUT_DIR_ENV)
    if not (destination or os.environ.get(BANKED_ENV)):
        _installed = True
        return
    # A swapped-in forward is loaded from source the compiler rewrites in
    # place; a cached .pyc beside it could be newer than an edit within
    # the same second and serve the old code. Set here, before any
    # candidate is imported, and inherited by every process this one
    # spawns.
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True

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
        group = _published(parallel, "world_group").cpu_group
        world_rank = dist.get_rank(group=group)
        check_world(parallel, world_rank, dist.get_world_size(group=group))
        # Every file the route reads is keyed by this run-wide rank: two
        # DP replicas each have a WORLD rank 0.
        rank = global_rank(parallel, world_rank)
        leader_count = global_dp_size(parallel)
        if leader_count < 1:
            raise RuntimeError("global dp_size must be positive for engine control")
        leader_rank = dp_leader_rank(parallel)
        tp_rank = int(getattr(parallel, "tp_rank", rank))
        attn_tp_rank = int(getattr(parallel, "attn_tp_rank", rank))
        replay_key = text_replay.install(scheduler)
        text_replay.write_capability(output_dir, rank, replay_key)

        # The swap's own agreements gather over SGLang's TP group, every
        # rank the recapture's collectives span, so a refusal on one rank
        # is a refusal on all. Under local control broadcast SGLang's
        # control gather spans one DP shard, and a shard that agreed alone
        # recaptured while another refused (sonle5/nexus-compiler#823).
        # Each shard still takes the swap in its own step, but the route
        # sends it only once every rank has paused in place, and
        # pause_vote has every shard pause after the same step; a paused
        # loop runs no MLP-sync gather (the per-step DP collective, on this
        # group) and broadcasts only within its shard, so these gathers
        # meet only each other. Under pp>1 the TP group is one stage's:
        # each stage runs the request in turn and SGLang folds the stages'
        # verdicts, so a WORLD gather would wait on stages that have not
        # received it.
        gather = compat.tp_all_gather()

        def bound(
            *,
            restore: bool = False,
            job: str,
            attempt: str,
            recapture_roles: str | None = None,
            forward: str | None = None,
            forward_sha256: str | None = None,
            stock_forward: bool = False,
        ):
            # A failure here still enters hot_reload, as its prepare-stage
            # error: a rank that skipped the swap's gathers would leave its
            # peers waiting in them.
            pre_error = None
            try:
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
                # Under the in_place pause a launched forward may still be
                # reading the weights; SGLang's own weight updates wait for
                # it the same way before touching them.
                scheduler.wait_for_launched_forward()
            except Exception as caught:
                pre_error = caught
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
                pre_error=pre_error,
            )

        setattr(scheduler, RPC_METHOD, bound)

        # The watchdog reads this rank's counter from the file this writes,
        # instead of asking for it over a control RPC. Asking was the r22
        # deadlock: every control RPC ends in handle_rpc_request's barrier
        # across both DP leaders, so a probe that reached one leader left
        # it in a collective its peer never joined.
        install_forward_progress_writer(
            scheduler, output_dir=output_dir, rank=rank, pid=os.getpid()
        )
        # #643 G36: a profiler attaches to this rank only through the
        # request file its poller reads, never through a control RPC.
        start_attach_poller(output_dir, rank)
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
                output_dir,
                global_rank_count(parallel),
                leaders=global_dp_size(parallel),
            )
            mount_attach_route(app, output_dir, global_rank_count(parallel))
        return None

    def before_http_setup(*args, **kwargs):
        app = compat.http_app()
        get_parallel, get_serving = compat.runtime_context()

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
                output_dir,
                global_rank_count(parallel),
                leaders=global_dp_size(parallel),
            )
            mount_attach_route(app, output_dir, global_rank_count(parallel))
        return None

    def around_handle_rpc_request(original, scheduler, recv_req, *args, **kwargs):
        """Run the swap as an ordinary SGLang control request.

        SGLang's own ``handle_rpc_request`` calls ``RPC_METHODS`` on the
        weight updater; the swap lives on the scheduler, so this answers
        for its one method in the same shape -- every rank runs it, the
        errors are gathered across the control group, and one merged
        ``RpcReqOutput`` goes back -- and hands every other method to
        SGLang untouched.
        """
        if recv_req.method != RPC_METHOD:
            return original(scheduler, recv_req, *args, **kwargs)
        error = None
        try:
            getattr(scheduler, RPC_METHOD)(**(recv_req.parameters or {}))
        except Exception as caught:
            error = str(caught) or repr(caught)
        errors = compat.control_all_gather()(error)
        errors = [item for item in dict.fromkeys(errors) if item is not None]
        return compat.rpc_output()(success=not errors, message="; ".join(errors))

    HookRegistry.register(_SCHEDULER_INIT_TARGET, after_scheduler_init, HookType.AFTER)
    HookRegistry.register(
        _HANDLE_RPC_TARGET, around_handle_rpc_request, HookType.AROUND
    )
    HookRegistry.register(_HTTP_SETUP_TARGET, before_http_setup, HookType.BEFORE)
    # Hook the class this tree actually builds, where it is knowable.
    # install() runs in every process, including schedulers that never
    # import the tokenizer worker module, so an unresolved target here
    # means "not this process" rather than "not this tree" -- the
    # refusal belongs in before_http_setup, which owns the app.
    worker_target = resolve_tokenizer_worker_target()
    if worker_target is None:
        print(
            "compiler engine control: tokenizer worker class is not loaded "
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
