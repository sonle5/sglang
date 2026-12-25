"""Schemas, environment names, routes and timeouts of the control plugin."""

from __future__ import annotations

import re

SCHEMA_VERSION = "compiler.sglang_engine_control.v4"


RECAPTURE_SCHEMA = "compiler.sglang_hot_reload_recapture.v2"


ACTIVE_JOB_ENV = "NEXUS_COMPILER_ACTIVE_JOB"


OUTPUT_DIR_ENV = "NEXUS_COMPILER_ENGINE_CONTROL_DIR"


MODULES_ENV = "NEXUS_COMPILER_ENGINE_CONTROL_MODULES"


#: ``{"path", "sha256", "record_dir"}`` of a banked forward to serve from
#: the boot capture on (l.339-341 final verification; banked_candidate).
BANKED_ENV = "NEXUS_COMPILER_BANKED_CANDIDATE"


#: The line a rank logs once the capture called the banked forward;
#: nexus-compiler's banked_candidate.proof reads it from the log.
BANKED_ACTIVATION = "compiler banked candidate active: forward {sha256}"


_INIT_ALL_CUDA_GRAPHS_TARGET = (
    "sglang.srt.managers.scheduler.Scheduler.init_all_cuda_graphs"
)


BASELINE_FORWARD_ATTR = "_compiler_baseline_forward"


WATCHDOG_SECONDS_ENV = "NEXUS_COMPILER_ENGINE_CONTROL_WATCHDOG_SECONDS"


RPC_METHOD = "compiler_hot_reload"


# How the route pauses generation around a swap: SGLang's own
# pause_generation, which every tokenizer worker routes and every DP leader
# receives through SGLang's control plane. in_place holds running requests
# where they are and resumes them on the new forward; every paused loop
# still calls increment_scheduler_iterations, which the progress writer
# hooks, so quiesce and prepare evidence keeps flowing.
SWAP_PAUSE_MODE = "in_place"


ROUTE = "/compiler/hot_reload"


# sonle5/nexus-compiler#823: what a swap's agreements span, declared on every
# answer of ROUTE. "tp_group": SGLang's TP group, every rank its recapture
# spans (compat.tp_all_gather, sonle5/sglang#59), so a load that fails on one
# rank is refused on every rank. An adapter without this field agreed within
# one attention-DP shard under local control broadcast.
SWAP_AGREEMENT = "tp_group"


# What a swap replaces, declared on every answer of ROUTE. "installed": one
# load may replace a candidate that is already installed: the same request
# undoes it on every rank as a restore does, installs the next one and
# captures its graphs once (hot_reload.py). An adapter without this field
# refuses a load until the installed candidate is restored.
SWAP_REPLACES = "installed"


# The request field ROUTE declares when its engine can replay recorded text.
# The contract: replay_text[i] is output token i of the request. Output token 0
# comes from prefill and stays the model's own, so replay_text[0] is never
# committed and the first decode step commits replay_text[1]. A request gives
# the list in sampling_params.custom_params[REPLAY_TEXT_KEY].
REPLAYS_TEXT = "replays_text"
REPLAY_TEXT_KEY = "replay_text"


# sonle5/nexus-compiler#643 G36 (attach.py): an external profiler attached
# to the engine's own rank processes for a bounded time, while it decodes.
ATTACH_ROUTE = "/compiler/attach_profiler"
ATTACH_SCHEMA = "compiler.sglang_attach_profiler.v1"
# The longest attach a request may ask for, and the time each rank gives
# the tool beyond it to inject, detach and write its files before the rank
# ends it.
ATTACH_MAX_MS = 60_000
ATTACH_GRACE_SECONDS = 120.0
# How long a rank waits for a tool it ended to exit before it writes its
# record anyway: no wait of the rank's is unbounded.
ATTACH_KILL_WAIT_SECONDS = 10.0
# How often each rank's poller reads the request file: a file read, never
# a control RPC, so a decoding rank is never stopped to receive it.
ATTACH_POLL_SECONDS = 1.0
# A rank's record for a second attaching request to its process: one hung
# both ranks of an engine in sonle5/nexus-compiler#643 G36 trial v6, so a
# process is attached once and the rank runs nothing for the second.
ATTACH_AGAIN_REFUSED = (
    "refused: this process was attached once already, and a second attach "
    "hung the engine (sonle5/nexus-compiler#643 G36 trial v6)"
)


HTTP_APP_PATH_ENV = "SGLANG_HTTP_SERVER_APP_PATH"


HTTP_APP_PATH = "compiler_adapter.http_app:app"


_DEFAULT_HTTP_APP_PATH = "sglang.srt.entrypoints.http_server:app"


REPLY_TIMEOUT_S = 600.0


# How long a rank may take to load a candidate, running its file's top-level
# code, before every rank refuses it (nexus-compiler#722; the user,
# 2026-12-16). ric1-rd's 266 rank loads took 0.07-0.14 s: kernels compile
# at first call, in the recapture, which this does not bound.
LOAD_DEADLINE_S = 60.0


LAST_RPC_SCHEMA = "compiler.control_last_rpc.v2"


TRANSACTION_SCHEMA = "compiler.sglang_hot_reload_transaction.v2"


DEFAULT_WATCHDOG_SECONDS = 600.0


FORWARD_WATCHDOG_SCHEMA = "compiler.forward_watchdog.v2"


#: The graphs that run the target model's forward, the one a candidate
#: replaces (l.357, Fig. 3 l.470-474). A speculative draft runs its own
#: model in its own graphs, which a whole-forward candidate never enters.
RECAPTURE_ROLES = (
    "target_decode",
    "target_verify",
    "target_prefill",
)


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


# How often a rank rewrites its progress record when only its counter and
# gauges changed (sonle5/sglang#37). A change of idle, paused or the prepare
# op is written at once. Four rewrites a second keep an idle rank's record
# fresh for the relay gate (polled every 0.5 s) and stay well inside
# QUIESCE_SETTLE_S, so a counter still moving shows in quiesce's second read.
PROGRESS_INTERVAL_S = 0.25


# Set on a scheduler whose run_batch already reports progress, so a second
# install() in the same process does not wrap the wrapper.
_PROGRESS_WRITER_FLAG = "_compiler_progress_writer_installed"


# The file the owner writes to ask every rank to ack an op, and the cache
# the step loop keeps so reading it costs a stat rather than a read. The
# owner is a different process from the schedulers, so this is the channel
# that replaces the RPC: a file the owner writes and each step loop polls.
_PREPARE_REQUEST_NAME = "prepare-request.json"


_PREPARE_CACHE_ATTR = "_compiler_prepare_cache"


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


# What the route answers when a control RPC did not reach, or was not
# answered by, every rank. Deliberately not 409: a 409 is the engine
# declining one candidate, which the client is entitled to void on its own
# and keep measuring the next window on the same boot. This says the engine
# itself is no longer trustworthy, so the run has to end and the tier has to
# be cold booted.
UNTRUSTED_STATUS = 503


_SCHEDULER_INIT_TARGET = "sglang.srt.managers.scheduler.Scheduler.__init__"


# The swap travels as an ordinary SGLang control request. SGLang's own
# handler only dispatches to its weight updater, so this hook routes
# RPC_METHOD to the rank's bound method and leaves everything else alone.
_HANDLE_RPC_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"


_HTTP_SETUP_TARGET = "sglang.srt.entrypoints.http_server._setup_and_run_http_server"


_TOKENIZER_WORKER_INIT_TARGET = (
    "sglang.srt.managers.tokenizer_manager.TokenizerManager.__init__"
)


# SGLANG_SET_CPU_AFFINITY's call, made in each scheduler process after the
# plugins load and before the model loads (affinity.py).
_SET_GPU_PROC_AFFINITY_TARGET = "sglang.srt.utils.process.set_gpu_proc_affinity"


_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


ATTENTION_DP_TOPOLOGY = "colocated_attention_dp"
