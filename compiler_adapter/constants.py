"""Schemas, environment names, routes and timeouts of the control plugin."""
from __future__ import annotations

import re



SCHEMA_VERSION = "nexusprof.sglang_engine_control.v3"


RECAPTURE_SCHEMA = "nexusprof.sglang_hot_reload_recapture.v1"


ACTIVE_JOB_ENV = "NEXUSPROF_ACTIVE_JOB"


OUTPUT_DIR_ENV = "NEXUSPROF_ENGINE_CONTROL_DIR"


MODULES_ENV = "NEXUSPROF_ENGINE_CONTROL_MODULES"


#: ``{"path", "sha256", "record_dir"}`` of a banked forward to serve from
#: the boot capture on (l.339-341 final verification; banked_candidate).
BANKED_ENV = "NEXUSPROF_BANKED_CANDIDATE"


#: The line a rank logs once the capture called the banked forward;
#: nexus-compiler's banked_candidate.proof reads it from the log.
BANKED_ACTIVATION = "nexusprof banked candidate active: forward {sha256}"


_INIT_ALL_CUDA_GRAPHS_TARGET = (
    "sglang.srt.managers.scheduler.Scheduler.init_all_cuda_graphs")


BASELINE_FORWARD_ATTR = "_nexusprof_baseline_forward"


WATCHDOG_SECONDS_ENV = "NEXUSPROF_ENGINE_CONTROL_WATCHDOG_SECONDS"


RPC_METHOD = "nexusprof_hot_reload"


SCHEDULER_PAUSE_RPC_METHOD = "nexusprof_pause_generation"


SCHEDULER_CONTINUE_RPC_METHOD = "nexusprof_continue_generation"


SCHEDULER_PAUSE_MODE = "in_place"


ROUTE = "/nexusprof/hot_reload"


HTTP_APP_PATH_ENV = "SGLANG_HTTP_SERVER_APP_PATH"


HTTP_APP_PATH = "compiler_adapter.http_app:app"


_DEFAULT_HTTP_APP_PATH = "sglang.srt.entrypoints.http_server:app"


REPLY_TIMEOUT_S = 600.0


DRAIN_TIMEOUT_S = 300.0


LAST_RPC_SCHEMA = "nexusprof.control_last_rpc.v1"


TRANSACTION_SCHEMA = "nexusprof.sglang_hot_reload_transaction.v1"


DEFAULT_WATCHDOG_SECONDS = 600.0


FORWARD_WATCHDOG_SCHEMA = "nexusprof.forward_watchdog.v1"


#: The graphs that run the target model's forward, the one a candidate
#: replaces (l.357, Fig. 3 l.470-474). A speculative draft runs its own
#: model in its own graphs, which a whole-forward candidate never enters.
RECAPTURE_ROLES = (
    "target_decode",
    "target_verify",
    "target_prefill",
)


RELAY_SEND_TIMEOUT_S = 30.0


# A relayed request waits out the owner's own deadline, plus room for the
# drain and the bookkeeping around it. Reading REPLY_TIMEOUT_S here keeps the
# two bounds from drifting apart: a relay that gave up earlier than the owner
# would report "owner unreachable" for a swap that actually landed, and the
# broker would blame a good digest and cold-reboot the engine.
RELAY_RECEIVE_MARGIN_S = 120.0


# How often a waiting relay re-checks that the owner still holds the
# election. Short enough that a dead owner is noticed promptly, long enough
# that the lock is not hammered for the length of a swap.
RELAY_POLL_SLICE_S = 1.0


# The scheduler DEALERs connect without ZMQ_IDENTITY, so a bound ROUTER sees
# auto-generated ids and cannot address a peer it has never heard from. Each
# rank-zero scheduler therefore announces its rank once at init, and the owner
# refuses to send until every expected rank has announced.
CONTROL_HELLO_PREFIX = "nexusprof-control-hello:"


CONTROL_HELLO_TIMEOUT_S = 90.0


CONTROL_POLL_SLICE_S = 1.0


#: One poll slice that received nothing, as distinct from the deadline
#: having passed. ``None`` already means the latter.
_NOTHING_YET = object()


CONTROL_RANKS_PARAMETER = "control_ranks"


# A collective control RPC (flush_cache, and anything else ending in
# handle_rpc_request's barrier) is proven to have cleared by every rank's
# forward counter advancing. r21's deadlock would otherwise only surface at
# the traffic client's 900 s timeout, after a boot has been spent.
PROGRESS_GATE_TIMEOUT_S = 90.0


# How long quiesce waits between its two progress reads. Long enough that a
# rank mid-batch advances its counter, short enough to be invisible next to
# a swap. r22's decode steps were 7-10 ms, so a second is three orders of
# magnitude of margin.
QUIESCE_SETTLE_S = 1.0


# Set on a scheduler whose run_batch already reports progress, so a second
# install() in the same process does not wrap the wrapper.
_PROGRESS_WRITER_FLAG = "_nexusprof_progress_writer_installed"


# The file the owner writes to ask every rank to ack an op, and the cache
# the step loop keeps so reading it costs a stat rather than a read. The
# owner is a different process from the schedulers, so this is the channel
# that replaces the RPC: a file the owner writes and each step loop polls.
_PREPARE_REQUEST_NAME = "prepare-request.json"


_PREPARE_CACHE_ATTR = "_nexusprof_prepare_cache"


# How long a rank's prepare ack stays good. A prepare is a promise that the
# rank was idle and ready for a collective; if the owner never commits,
# the promise has to lapse rather than authorise a collective minutes
# later against state that has moved on.
PREPARE_TTL_S = 30.0


# How long the owner waits for every rank to publish its ack, and how often
# it re-reads the files while waiting. The ack rides the next step or idle
# pass, so it arrives within a step time (7-10 ms in r22) on a live engine;
# the budget is for a rank that is wedged, which is the case this refuses.
PREPARE_TIMEOUT_S = 20.0


PREPARE_POLL_S = 0.05


# The only pause mode this route uses for a collective swap. In image
# sha256:bc9c6e337f99 (a digest, not an SGLang commit), a single
# TokenizerManager's pause_generation dispatches to the scheduler only when
# the mode is not "abort"; abort therefore leaves each scheduler's on_idle
# hook running, which is where this plugin publishes prepare and quiesce
# evidence. Multi-tokenizer configurations bypass the tokenizer workers'
# broadcast and pause schedulers directly.
COLLECTIVE_SWAP_PAUSE_MODE = "abort"


_PUBLISHING_PAUSE_MODES = frozenset({COLLECTIVE_SWAP_PAUSE_MODE})


# What the route answers when a control RPC did not reach, or was not
# answered by, every rank. Deliberately not 409: a 409 is the engine
# declining one candidate, which the client is entitled to void on its own
# and keep measuring the next window on the same boot. This says the engine
# itself is no longer trustworthy, so the run has to end and the tier has to
# be cold booted.
UNTRUSTED_STATUS = 503


OWNER_SCHEMA = "nexusprof.engine_control_owner.v1"


_SCHEDULER_INIT_TARGET = (
    "sglang.srt.managers.scheduler.Scheduler.__init__")


_HTTP_SETUP_TARGET = (
    "sglang.srt.entrypoints.http_server._setup_and_run_http_server")


_TOKENIZER_WORKER_INIT_TARGET = (
    "sglang.srt.managers.tokenizer_manager.TokenizerManager.__init__")


_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


ATTENTION_DP_TOPOLOGY = "colocated_attention_dp"
