"""The addressed scheduler RPC channel, its hello, and the RPC worker."""

from __future__ import annotations

import asyncio
import concurrent.futures as futures
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Callable

from . import compat
from .constants import (
    _NOTHING_YET,
    CONTROL_HELLO_PREFIX,
    CONTROL_HELLO_TIMEOUT_S,
    CONTROL_POLL_SLICE_S,
    CONTROL_RANKS_PARAMETER,
    REPLY_TIMEOUT_S,
    RPC_METHOD,
)
from .errors import ControlDeliveryError, ControlUndelivered


def _encode_rpc(obj) -> bytes:
    """Serialize one control object the way the schedulers expect it.

    ``sock_send`` writes a single frame, but a ROUTER must prepend the peer
    identity, so the payload has to be encoded here and sent with
    ``send_multipart``. Both branches mirror ``sock_send`` exactly, including
    the pickle protocol, so the scheduler's ``sock_recv`` is unchanged.
    """
    io_struct = compat.io_struct()

    if io_struct._USE_PICKLE_IPC:
        import pickle

        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return io_struct.msgpack_encode(obj)


def _decode_rpc(data: bytes):
    io_struct = compat.io_struct()

    if io_struct._USE_PICKLE_IPC:
        import pickle

        return pickle.loads(data)
    return io_struct.msgpack_decode(data)


def _hello_rank(reply) -> int | None:
    """The rank an identity announcement claims, or None for a real reply."""
    message = getattr(reply, "message", None)
    if message is None and isinstance(reply, dict):
        message = reply.get("message")
    if not isinstance(message, str):
        return None
    if not message.startswith(CONTROL_HELLO_PREFIX):
        return None
    try:
        record = json.loads(message[len(CONTROL_HELLO_PREFIX) :])
    except ValueError:
        return None
    rank = record.get("rank")
    return rank if isinstance(rank, int) else None


class _AddressedSchedulerChannel:
    """One addressed request per rank, and a reply required from every rank.

    The channel this replaces sent ``fanout`` copies of one request on a
    single bound DEALER and trusted ZMQ round-robin to spread them over the
    scheduler peers. Round-robin only balances over peers that are connected
    *and have queue space at send time*, so a leader busy inside a forward
    pass can take two copies while its peer takes none. r21 measured exactly
    that: poll ``12f26c66`` reached DP0 twice and DP1 never.

    That is unrecoverable rather than merely slow, because
    ``Scheduler.handle_rpc_request`` ends in ``barrier(tp_group.cpu_group)``
    whatever the method body did -- the barrier is outside its ``try``. A rank
    that receives the request enters a collective its peers never join, and
    under attention-DP the peer is meanwhile inside ``dp_attn.all_gather`` on
    the same process group. Two different collectives on one group never
    clear, so no timeout inside the method could rescue it.

    The fix is therefore delivery, not detection: address one request to each
    rank by identity under ``ROUTER_MANDATORY`` so an unroutable peer raises
    before any rank is committed, and require a reply from every rank.
    """

    def __init__(
        self,
        socket,
        *,
        expected_ranks,
        encode,
        decode,
        make_request,
        hello_timeout_s: float = CONTROL_HELLO_TIMEOUT_S,
        reply_timeout_s: float = REPLY_TIMEOUT_S,
        slice_s: float = CONTROL_POLL_SLICE_S,
        control_ranks=None,
        ranks_gone=None,
    ) -> None:
        self._socket = socket
        # The ranks that own an RPC socket, named rather than counted: with
        # attention-DP the DP leaders are global ranks (0 and 2 for DP2/TP2),
        # so range(len(...)) would name ranks that can never answer.
        self._expected_ranks = tuple(sorted(expected_ranks))
        self._control_ranks = _control_rank_sets(self._expected_ranks, control_ranks)
        self._encode = encode
        self._decode = decode
        self._make_request = make_request
        self._hello_timeout = hello_timeout_s
        self._reply_timeout = reply_timeout_s
        self._slice = slice_s
        #: Which of the addressed ranks are provably gone, or ``None`` to
        #: not ask. A reply cannot arrive from a process that has exited,
        #: so waiting out the bound after that is time the engine's lease
        #: pays for nothing.
        self._ranks_gone = ranks_gone
        self._identities: dict[int, bytes] = {}
        #: DP leaders that announced but are not addressed roots. SGLang's
        #: own broadcast runs the request on them and they reply on their
        #: DEALER; those replies are expected, not a stale map (#2263).
        self._unaddressed: set[bytes] = set()

    @property
    def identities(self) -> dict[int, bytes]:
        return dict(self._identities)

    def _receive(self, deadline: float, *, yield_empty_slices: bool = False):
        """One (identity, object) pair, or None once the deadline passes.

        ``yield_empty_slices`` returns :data:`_NOTHING_YET` for a poll
        slice that received nothing, so a caller can act between slices
        while the deadline still stands. Without it this blocks for the
        whole remaining bound, which is why a peer that had already
        exited was still waited out in full.
        """
        zmq = compat.zmq()

        while time.monotonic() < deadline:
            try:
                frames = self._socket.recv_multipart()
            except zmq.Again:
                if yield_empty_slices:
                    return _NOTHING_YET
                continue
            if len(frames) < 2:
                continue
            return frames[0], self._decode(frames[-1])
        return None

    def learn_identities(self, context: str = "") -> None:
        expected = set(self._expected_ranks)
        if expected <= set(self._identities):
            return
        deadline = time.monotonic() + self._hello_timeout
        while not expected <= set(self._identities):
            received = self._receive(deadline)
            if received is None:
                break
            identity, reply = received
            rank = _hello_rank(reply)
            if rank is None:
                continue
            # Under attention-DP every DP leader owns a DEALER and announces,
            # but without the local-control flag only root 0 is addressed;
            # SGLang's own broadcast reaches the others (#2263).
            if rank not in expected:
                self._unaddressed.add(identity)
                continue
            self._identities[rank] = identity
        if not expected <= set(self._identities):
            missing = [
                rank for rank in self._expected_ranks if rank not in self._identities
            ]
            raise ControlUndelivered(
                f"scheduler ranks {missing} of "
                f"{list(self._expected_ranks)} never "
                f"announced a control identity within "
                f"{self._hello_timeout:.0f} s"
                f"{context}; ranks {sorted(self._identities)} did. Refusing "
                "to send: a partial delivery would enter "
                "handle_rpc_request's barrier on a subset of ranks and never "
                "clear"
            )

    def call(self, request: dict):
        zmq = compat.zmq()

        ranks = sorted(self._identities)
        method = request.get("method", RPC_METHOD)
        base = request.get("parameters", request)
        poll = base.get("poll") if isinstance(base, dict) else None
        context = f" for {method}"
        if poll:
            context += f" poll {poll}"
        self.learn_identities(context)
        ranks = sorted(self._identities)
        delivered: list[int] = []
        for rank in ranks:
            parameters = dict(base)
            # The root identifies the addressed RPC owner. SGLang then
            # broadcasts that request across the root's TP group, so the
            # payload must also name every rank expected to execute it.
            parameters["control_rank"] = rank
            parameters[CONTROL_RANKS_PARAMETER] = list(self._control_ranks[rank])
            payload = self._encode(self._make_request(method, parameters))
            try:
                self._socket.send_multipart([self._identities[rank], payload])
            except zmq.ZMQError as error:
                kind = ControlUndelivered if not delivered else (ControlDeliveryError)
                raise kind(
                    f"scheduler rank {rank} is not routable ({error}); "
                    f"{method}{f' poll {poll}' if poll else ''} reached "
                    f"ranks {delivered} and a partial delivery would "
                    "deadlock the barrier"
                ) from error
            delivered.append(rank)
        by_identity = {identity: rank for rank, identity in self._identities.items()}
        replies: dict[int, object] = {}
        started = time.monotonic()
        deadline = started + self._reply_timeout
        while len(replies) < len(ranks):
            received = self._receive(
                deadline, yield_empty_slices=self._ranks_gone is not None
            )
            if received is None:
                break
            if received is _NOTHING_YET:
                gone = self._dead_ranks(ranks, replies)
                if gone:
                    raise ControlDeliveryError(
                        f"scheduler ranks {gone} exited while {method}"
                        f"{f' poll {poll}' if poll else ''} was "
                        f"outstanding, after "
                        f"{time.monotonic() - started:.0f} s of a "
                        f"{self._reply_timeout:.0f} s bound; ranks "
                        f"{sorted(replies)} replied. No reply can arrive: "
                        "cold-boot this engine"
                    )
                continue
            identity, reply = received
            hello = _hello_rank(reply)
            if hello is not None:
                # A leader that announces after learning finished is read
                # here; its later reply must not look like a stale map.
                if hello not in self._identities:
                    self._unaddressed.add(identity)
                continue
            if identity in self._unaddressed:
                continue
            rank = by_identity.get(identity)
            if rank is None:
                raise ControlDeliveryError(
                    f"{method} drew a reply from an unknown scheduler "
                    "identity; the rank-to-identity map is stale"
                )
            replies[rank] = reply
        missing = [rank for rank in ranks if rank not in replies]
        if missing:
            raise ControlDeliveryError(
                f"scheduler ranks {missing} never replied to {method}"
                f"{f' poll {poll}' if poll else ''} within "
                f"{self._reply_timeout:.0f} s; ranks {sorted(replies)} did"
            )
        ordered = [replies[rank] for rank in ranks]
        return ordered if len(ordered) > 1 else ordered[0]

    def _dead_ranks(self, ranks, replies) -> list[int]:
        """The gone ranks that explain a reply still owed.

        A root answers for its whole collective scope, so a dead rank
        anywhere in that scope is why the root's reply never comes. Under
        TP2 with one root, rank 1's exit is exactly what silences rank 0 --
        the beta TP2 case -- so intersecting with the addressed roots
        alone would find nothing and wait out the bound.

        A root that already replied is not blamed: its scope's deaths no
        longer explain anything outstanding.
        """
        if self._ranks_gone is None:
            return []
        owed = [rank for rank in ranks if rank not in replies]
        covered = set()
        for root in owed:
            covered.update(self._control_ranks.get(root, (root,)))
        return [rank for rank in self._ranks_gone() if rank in covered]


def _bind_addressed_scheduler_socket(context, endpoint: str):
    """Bind the ROUTER the schedulers' DEALERs connect to.

    SGLang's ``get_zmq_socket`` cannot be reused: its ``config_socket``
    raises ``Unsupported socket type`` for ROUTER, since it only knows the
    PUSH/PULL/DEALER shapes the engine itself binds.
    """
    zmq = compat.zmq()

    # PortArgs carries a bare filesystem path for the ipc case in some
    # engine versions, and zmq's bind needs the scheme.
    if "://" not in endpoint:
        endpoint = f"ipc://{endpoint}"
    socket = context.socket(zmq.ROUTER)
    # Without this an unroutable identity is dropped silently, which is the
    # failure this channel exists to remove.
    socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
    if endpoint.startswith("tcp://["):
        socket.setsockopt(zmq.IPV6, 1)
    socket.setsockopt(zmq.SNDHWM, 0)
    socket.setsockopt(zmq.RCVHWM, 0)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, int(CONTROL_POLL_SLICE_S * 1000))
    socket.bind(endpoint)
    return socket


def _control_rank_sets(expected_ranks, control_ranks):
    """Map each addressed RPC root to its collective scheduler scope."""
    expected_ranks = tuple(expected_ranks)
    if control_ranks is None:
        return {rank: (rank,) for rank in expected_ranks}
    if not isinstance(control_ranks, dict):
        raise ValueError("control_ranks must map RPC roots to scheduler ranks")
    if set(control_ranks) != set(expected_ranks):
        raise ValueError(
            "control_ranks must name exactly the addressed RPC roots "
            f"{list(expected_ranks)}"
        )
    normalized = {}
    for root in expected_ranks:
        ranks = control_ranks[root]
        if not isinstance(ranks, (list, tuple)):
            raise ValueError(f"control_ranks[{root}] must be a list of scheduler ranks")
        if (
            not ranks
            or any(type(rank) is not int or rank < 0 for rank in ranks)
            or len(set(ranks)) != len(ranks)
        ):
            raise ValueError(
                f"control_ranks[{root}] must contain unique non-negative "
                "integer scheduler ranks"
            )
        if root not in ranks:
            raise ValueError(f"control_ranks[{root}] must contain its RPC root")
        normalized[root] = tuple(ranks)
    return normalized


def _control_rpc_scopes(ranks: int, control_fanout: int):
    """The scheduler ranks reached by each addressed RPC root.

    In image d7b49324, ``SchedulerRequestReceiver`` pulls control requests
    only at ``attn_tp_rank == 0`` and broadcasts each one over either the
    whole TP group or its local attention-TP/CP group. The supported
    topologies therefore partition the process ranks into equal contiguous
    collective scopes, one scope per RPC root.
    """
    if type(ranks) is not int or ranks <= 0:
        raise ValueError("scheduler rank count must be a positive integer")
    if type(control_fanout) is not int or control_fanout <= 0:
        raise ValueError("control fan-out must be a positive integer")
    if ranks % control_fanout:
        raise ValueError(
            f"{ranks} scheduler ranks do not partition into "
            f"{control_fanout} collective scopes"
        )
    width = ranks // control_fanout
    return tuple(tuple(range(root, root + width)) for root in range(0, ranks, width))


def _control_channel_wiring(ranks: int, control_fanout: int):
    """The RPC roots and their collective scopes for one engine topology."""
    scopes = _control_rpc_scopes(ranks, control_fanout)
    return (
        tuple(scope[0] for scope in scopes),
        {scope[0]: scope for scope in scopes},
    )


def _control_rank_matches(control_rank, rank: int, control_ranks=None) -> None:
    """Refuse a request that reached a rank outside its declared scope."""
    if control_rank is None:
        return
    root = int(control_rank)
    if control_ranks is None:
        if root != int(rank):
            raise RuntimeError(
                f"control RPC addressed to rank {control_rank} reached rank "
                f"{rank}; the rank-to-identity map is wrong"
            )
        return
    if not isinstance(control_ranks, (list, tuple)):
        raise RuntimeError(
            f"control RPC root rank {root} has malformed collective ranks"
        )
    if (
        not control_ranks
        or any(type(item) is not int or item < 0 for item in control_ranks)
        or len(set(control_ranks)) != len(control_ranks)
    ):
        raise RuntimeError(
            f"control RPC root rank {root} has malformed collective ranks"
        )
    if root not in control_ranks:
        raise RuntimeError(
            f"control RPC root rank {root} is not in collective ranks {control_ranks}"
        )
    if int(rank) not in control_ranks:
        raise RuntimeError(
            f"control RPC addressed to root rank {root} reached rank {rank} "
            f"outside collective ranks {control_ranks}"
        )


def read_forward_progress(output_dir, ranks) -> dict:
    """Each rank's counter, write time and idle state."""
    directory = Path(output_dir) / "progress"
    counters = {}
    for rank in ranks:
        path = directory / f"rank-{rank}.json"
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if record.get("rank") != rank:
            continue
        counters[rank] = (
            record.get("poll"),
            record.get("forward_ct"),
            record.get("monotonic_ns"),
            record.get("idle"),
        )
    return counters


def _announce_control_identity(scheduler, *, rank: int) -> bool:
    """Let the owner's ROUTER map this rank to its DEALER identity."""
    channels = getattr(scheduler, "ipc_channels", None)
    socket = getattr(channels, "recv_from_rpc", None)
    if socket is None:
        # Only rank-zero schedulers own an RPC socket, so only they can be
        # addressed; the others reach the barrier through the collective.
        return False
    RpcReqOutput, sock_send = compat.rpc_output()

    sock_send(
        socket,
        RpcReqOutput(
            success=True,
            message=CONTROL_HELLO_PREFIX
            + json.dumps({"rank": int(rank), "pid": os.getpid()}),
        ),
    )
    return True


def collect_ranks(directory: Path, expected: int) -> tuple[list, list]:
    """The records found under one attempt, and the ranks missing."""
    records = [
        json.loads(path.read_text()) for path in sorted(directory.glob("rank-*.json"))
    ]
    seen = {record["rank"] for record in records}
    return records, [rank for rank in range(expected) if rank not in seen]


class _RpcWorker:
    """One socket, created and used on one background thread."""

    def __init__(
        self,
        socket_factory: Callable[[], object],
        call: Callable[[object, dict], object],
    ) -> None:
        self._socket_factory = socket_factory
        self._call = call
        self._jobs = queue.Queue()
        thread = threading.Thread(
            target=self._run,
            name="nexusprof-engine-control-rpc",
            daemon=True,
        )
        thread.start()

    def _run(self) -> None:
        try:
            socket = self._socket_factory()
        except BaseException as error:
            while True:
                _, future = self._jobs.get()
                future.set_exception(error)
                self._jobs.task_done()
        while True:
            parameters, future = self._jobs.get()
            try:
                future.set_result(self._call(socket, parameters))
            except BaseException as error:
                future.set_exception(error)
            finally:
                self._jobs.task_done()

    def submit(self, parameters: dict) -> futures.Future:
        future = futures.Future()
        self._jobs.put((parameters, future))
        return future


def _consume_future(future: futures.Future) -> None:
    try:
        future.exception()
    except BaseException:
        pass


async def _await_rpc(
    worker: _RpcWorker,
    parameters: dict,
    outstanding: list[str],
):
    """Await one RPC, latching cancellation before serialization releases."""
    future = worker.submit(parameters)
    try:
        reply = await asyncio.shield(asyncio.wrap_future(future))
    except asyncio.CancelledError:
        outstanding.append(parameters["attempt"])
        future.add_done_callback(_consume_future)
        raise
    if reply is None:
        outstanding.append(parameters["attempt"])
    return reply
