"""The graph pool and the recapture of the graphs that run the forward."""

from __future__ import annotations

import itertools
import time
import types
import weakref

from . import compat
from .constants import RECAPTURE_ROLES
from .errors import Refused

# Graph owners are compared across a recapture, but the old owner is freed
# before the new one is captured. ``id()`` alone is not identity there: the
# replacement can reuse the freed address. This map holds only a weakref and
# a stable token per address, so a dead owner's token dies with it and a new
# owner at the same address receives a different token. CPU fixtures that
# cannot be weakly referenced keep a strong marker instead.
_GRAPH_IDENTITIES: dict[int, tuple[object, int]] = {}


_GRAPH_IDENTITY_SEQUENCE = itertools.count(1)


def _graph_identity(value) -> int:
    """A stable identity token for one live graph owner.

    ``id(value)`` is only unique while the object is alive. Recapture frees
    the old owner first, so the new owner may take its address; returning
    the address would then make the replacement look like the old graph.
    """
    address = id(value)
    found = _GRAPH_IDENTITIES.get(address)
    if found is not None:
        marker = found[0]
        alive = marker() if isinstance(marker, weakref.ref) else marker
        if alive is value:
            return found[1]
    try:
        marker = weakref.ref(value)
    except TypeError:
        marker = value
    identity = next(_GRAPH_IDENTITY_SEQUENCE)
    _GRAPH_IDENTITIES[address] = (marker, identity)
    return identity


def _graph_record(runner, attribute: str) -> dict:
    owner = getattr(runner, attribute, None)
    if owner is None:
        mode = "absent"
    elif owner is getattr(runner, "eager_runner", None):
        mode = "eager"
    else:
        mode = "graph"
    return {
        "runner": type(runner).__name__,
        "owner": type(owner).__name__ if owner is not None else None,
        "object_id": None if owner is None else _graph_identity(owner),
        "mode": mode,
    }


def _target_graphs(model_runner, *, speculative: bool) -> dict:
    decode = _graph_record(model_runner, "decode_cuda_graph_runner")
    graphs = {
        "target_prefill": _graph_record(model_runner, "prefill_cuda_graph_runner"),
        "target_decode": decode,
    }
    if speculative:
        width = None
        get_width = getattr(model_runner, "decode_num_tokens_per_req", None)
        if callable(get_width):
            value = get_width()
            if isinstance(value, int) and not isinstance(value, bool):
                width = value
        graphs["target_verify"] = {
            **decode,
            "forward_mode": "TARGET_VERIFY",
            "num_tokens_per_req": width,
        }
    else:
        graphs["target_verify"] = {
            "runner": type(model_runner).__name__,
            "owner": None,
            "object_id": None,
            "mode": "absent",
            "forward_mode": "TARGET_VERIFY",
            "num_tokens_per_req": None,
        }
    return graphs


def _graph_owners(graphs: dict) -> set[str]:
    """Roles whose boot-time owner is a graph and needs recapture."""
    return {role for role, graph in graphs.items() if graph["mode"] == "graph"}


def _innermost(function):
    while isinstance(getattr(function, "__wrapped__", None), types.FunctionType):
        function = function.__wrapped__
    return function


def _graph_pool(owner):
    backend = getattr(owner, "backend", None)
    return getattr(backend, "_pool", None)


def _saved_pool_has_live_owner(saved_pool, pool_owners) -> bool:
    """Whether a graph outside the drop set still owns the saved pool."""
    return saved_pool is not None and any(
        _graph_pool(owner) is saved_pool for owner in pool_owners
    )


def _captured_pool_owners(
    runner,
    attributes: tuple[str, ...],
) -> list:
    eager = getattr(runner, "eager_runner", None)
    owners = []
    for attribute in attributes:
        owner = getattr(runner, attribute, None)
        if owner not in (None, eager):
            owners.append(owner)
    return owners


def _scheduler_pool_owners(scheduler, excluded_roles: set[str]) -> list:
    """Graph owners outside the target graphs this recapture is dropping.

    Target roles are dropped per role. Every draft runner's graphs stay live
    owners: SGLang's graph pool is shared, and a recapture never drops them.
    """
    owners = []
    runners = list(
        getattr(
            scheduler.tp_worker,
            "model_runner_list",
            None,
        )
        or [scheduler.tp_worker.model_runner]
    )
    for runner in runners:
        attributes = []
        target_prefill_dropped = "target_prefill" in excluded_roles
        target_decode_dropped = bool(
            {"target_decode", "target_verify"} & excluded_roles
        )
        if not target_prefill_dropped:
            attributes.append("prefill_cuda_graph_runner")
        if not target_decode_dropped:
            attributes.append("decode_cuda_graph_runner")
        owners.extend(_captured_pool_owners(runner, tuple(attributes)))
    for runner in _draft_runners(scheduler):
        owners.extend(
            _captured_pool_owners(
                runner, ("prefill_cuda_graph_runner", "decode_cuda_graph_runner")
            )
        )
    return owners


def _drop_elastic_cuda_graph_state_preserving_pool(
    *,
    decode_runner,
    eager_runner,
    pool_owners=(),
) -> None:
    """Drop graph state without orphaning the process-shared graph pool.

    SGLang's helper clears the global pool handle so a capture cannot trip
    the allocator's live-graph assertion. Restore that handle only when a
    graph outside the drop set still owns it; otherwise the saved pool is the
    dropped decode graph's own pool, and reusing it is exactly what the drop
    prevents.
    """
    cuda_graph_setup = compat.cuda_graph_setup()
    graph_pool = compat.graph_pool()

    saved_pool = graph_pool.get_global_graph_memory_pool()
    restore_saved_pool = _saved_pool_has_live_owner(saved_pool, pool_owners)
    try:
        cuda_graph_setup.drop_elastic_cuda_graph_state(
            decode_runner=decode_runner,
            eager_runner=eager_runner,
        )
    finally:
        if restore_saved_pool:
            graph_pool.set_global_graph_memory_pool(saved_pool)


def _draft_runners(scheduler) -> list:
    """Every distinct draft model runner this scheduler owns.

    SGLang's speculative workers expose their runners under several names
    across versions, so each is tried in turn and the result de-duplicated
    by identity: one physical runner reached twice would be recaptured
    twice and charged twice.
    """
    worker = scheduler.draft_worker
    if worker is None:
        return []
    runners = []
    by_role = getattr(worker, "weight_update_runners", None)
    if callable(by_role):
        runners = [runner for role, runner in by_role() if role == "draft"]
    if not runners:
        finder = getattr(worker, "_draft_model_runners", None)
        if callable(finder):
            runners = list(finder())
    if not runners:
        runners = list(getattr(worker, "draft_runners", ()))
    if not runners:
        runner = getattr(worker, "draft_model_runner", None)
        if runner is not None:
            runners = [runner]
    unique = []
    seen = set()
    for runner in runners:
        if id(runner) not in seen:
            seen.add(id(runner))
            unique.append(runner)
    return unique


def _release_prefill_graph(
    model_runner,
    *,
    collect: bool = True,
    pool_owners=(),
) -> None:
    eager = model_runner.eager_runner
    owner = model_runner.prefill_cuda_graph_runner
    if owner in (None, eager):
        return
    backend = getattr(owner, "backend", None)
    cleanup = getattr(backend, "cleanup", None)
    if not callable(cleanup):
        raise Refused(
            "graph recapture cannot release the old prefill graph owner: "
            "its backend has no cleanup method"
        )
    cleanup()
    model_runner.prefill_cuda_graph_runner = None
    del owner, eager
    if collect:
        _collect_replaced_eager_runner(pool_owners=pool_owners)


def _prepare_runner_graph_recapture(
    model_runner,
    *,
    pool_owners=(),
) -> None:
    eager = model_runner.eager_runner
    owner = model_runner.decode_cuda_graph_runner
    # Drop the model runner's reference before cleanup. SGLang's helper
    # collects and empties the device cache, but the runner's static input
    # buffers would stay alive if this attribute still owned them.
    if owner not in (None, eager):
        model_runner.decode_cuda_graph_runner = None
    # Prepare the capture the way SGLang's elastic recapture does:
    # release the live graphs (capturing over them trips the caching
    # allocator's use_count assert), refresh the DeepGEMM budget, and
    # clear the warmed flag so the new runner warms up again.
    # Without the warmup the capture records almost nothing.
    cuda_graph_setup = compat.cuda_graph_setup()

    if owner not in (None, eager):
        _drop_elastic_cuda_graph_state_preserving_pool(
            decode_runner=owner,
            eager_runner=eager,
            pool_owners=pool_owners,
        )
    cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(model_runner)
    model_runner._kernel_warmed_up = False


def _collect_replaced_eager_runner(*, pool_owners=()) -> None:
    """Collect a released graph owner and empty it from the device cache,
    keeping the shared graph pool while another graph still owns it."""
    _drop_elastic_cuda_graph_state_preserving_pool(
        decode_runner=None,
        eager_runner=None,
        pool_owners=pool_owners,
    )


def _resolve_recapture_roles(
    scheduler,
    requested: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Resolve graph roles before the forward is changed."""
    if requested is not None:
        if not requested:
            raise Refused("recapture roles must not be empty")
        unknown = sorted(set(requested) - set(RECAPTURE_ROLES))
        if unknown:
            raise Refused("unknown recapture roles: " + ", ".join(unknown))
        if len(set(requested)) != len(requested):
            raise Refused("recapture roles must not contain duplicates")

    speculative = not scheduler.spec_algorithm.is_none()
    graphs = _target_graphs(scheduler.tp_worker.model_runner, speculative=speculative)
    if (
        speculative
        and requested is not None
        and "target_decode" in requested
        and "target_verify" not in requested
    ):
        # Under speculative decoding one graph owner serves both roles.
        raise Refused(
            "a speculative target_decode requires explicit target_verify in "
            "recapture_roles"
        )

    graph_owners = _graph_owners(graphs)
    roles = graph_owners if requested is None else set(requested)
    missing = [
        (role, graphs.get(role, {"mode": "absent"})["mode"])
        for role in roles
        if role not in graph_owners
    ]
    if missing:
        detail = ", ".join(f"{role} ({mode})" for role, mode in sorted(missing))
        raise Refused(f"recapture roles are not graph-backed at boot: {detail}")
    return tuple(role for role in RECAPTURE_ROLES if role in roles)


def _recapture_target(
    model_runner,
    roles: set[str],
    pool_owners=(),
) -> list[str]:
    recaptured = []
    eager = model_runner.eager_runner
    decode_roles = {"target_decode", "target_verify"} & roles
    owners = list(pool_owners)
    prefill_was_graph = (
        "target_prefill" in roles
        and model_runner.prefill_cuda_graph_runner not in (None, eager)
    )
    if "target_prefill" in roles:
        _release_prefill_graph(
            model_runner, collect=not decode_roles, pool_owners=owners
        )
    if decode_roles and model_runner.decode_cuda_graph_runner not in (None, eager):
        _prepare_runner_graph_recapture(model_runner, pool_owners=owners)
        model_runner.recapture_decode_cuda_graph()
        recaptured.extend(
            role for role in ("target_decode", "target_verify") if role in decode_roles
        )
    if prefill_was_graph:
        model_runner.init_prefill_cuda_graph()
        recaptured.append("target_prefill")
    return recaptured


def _recapture_engine(
    scheduler,
    topology: dict,
    recapture_roles: tuple[str, ...] | None = None,
    role_seconds: dict | None = None,
) -> tuple[list[str], list[str]]:
    """Recapture the declared roles and return role and physical phases.

    ``role_seconds`` receives each role group's own recapture cost.
    """
    if recapture_roles is None:
        recapture_roles = _resolve_recapture_roles(scheduler, None)
    target_runners = list(
        getattr(
            scheduler.tp_worker,
            "model_runner_list",
            [scheduler.tp_worker.model_runner],
        )
        or [scheduler.tp_worker.model_runner]
    )
    roles = set(recapture_roles)
    recaptured = []
    target_roles = {
        "target_decode",
        "target_verify",
        "target_prefill",
    } & roles
    if len(target_runners) > 1 and target_roles:
        raise RuntimeError("target graph roles require exactly one model runner")
    target_started = time.perf_counter()
    for runner in target_runners if target_roles else ():
        recaptured.extend(
            _recapture_target(
                runner,
                roles,
                pool_owners=_scheduler_pool_owners(scheduler, roles),
            )
        )
    target_seconds = time.perf_counter() - target_started
    if role_seconds is not None:
        role_seconds.update(
            {
                "target": target_seconds,
                "roles": list(recapture_roles),
            }
        )
    missing = [
        role for role in RECAPTURE_ROLES if role in roles and role not in recaptured
    ]
    if missing:
        raise RuntimeError(
            "graph recapture did not produce every required graph: "
            + ", ".join(missing)
        )
    missing = sorted(roles - set(_graph_ids(scheduler)))
    if missing:
        raise RuntimeError(
            "graph owners present at boot disappeared after recapture: "
            + ", ".join(missing)
        )
    phases = []
    if roles & {"target_decode", "target_verify"}:
        phases.append("target:0:decode")
    if "target_prefill" in roles:
        phases.append("target:0:prefill")
    return recaptured, phases


def _graph_ids(scheduler) -> dict[str, int]:
    """The live graph owner of every graph-backed role, by identity token."""
    graphs = _target_graphs(
        scheduler.tp_worker.model_runner,
        speculative=not scheduler.spec_algorithm.is_none(),
    )
    return {
        role: graph["object_id"]
        for role, graph in graphs.items()
        if graph["mode"] == "graph"
    }
