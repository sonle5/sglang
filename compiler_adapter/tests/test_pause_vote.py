"""The attention-DP pause vote (pause_vote.py, sonle5/sglang#29).

In-process: the vote's take, launch and agreement on SGLang's own
``PauseState`` (its module read from this fork's ``python/``, with
io_struct's two requests as stand-ins), and the MLP-sync rows it builds and
reads.

Through SGLang: two Gloo ranks, each a process with the adapter's hooks
installed by ``plugin.install()`` and applied by SGLang's ``HookRegistry``,
run each of SGLang's nine event loops for real (intake, pause and continue,
the attention-DP adapter and its MLP-sync gather) with a batch every step.
Under local control broadcast each rank's socket delivers an in-place pause,
two steps apart. Both must pause after the same step: a group that paused
alone would stop gathering, and the other would wait in the gather, never
taking its own pause. Ported from sonle5/sglang#31's
``TestPauseUnderLocalControlBroadcast``. These ranks need SGLang's import
dependencies, and the tests skip without them.
"""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import traceback
import types
from pathlib import Path

import pytest
import torch

from compiler_adapter import pause_vote

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "python"
PAUSE_STATE = (
    PYTHON / "sglang" / "srt" / "managers" / "scheduler_components" / "pause_state.py"
)

pytestmark = pytest.mark.skipif(
    not PAUSE_STATE.is_file(), reason="no SGLang source beside compiler_adapter"
)


class _Pause:
    """io_struct's PauseGenerationReqInput, as the take reads it."""

    def __init__(self, mode="in_place"):
        self.mode = mode


class _Continue:
    """io_struct's ContinueGenerationReqInput, as the take reads it."""


@pytest.fixture
def pause_state(monkeypatch):
    """A new SGLang ``PauseState``; ``pause_needs_vote`` says yes."""
    io_struct = types.ModuleType("sglang.srt.managers.io_struct")
    io_struct.PauseGenerationReqInput = _Pause
    io_struct.ContinueGenerationReqInput = _Continue
    monkeypatch.setitem(sys.modules, io_struct.__name__, io_struct)
    spec = importlib.util.spec_from_file_location("_sglang_pause_state", PAUSE_STATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(pause_vote, "pause_needs_vote", lambda: True)
    return module.PauseState()


def _take(state, received, *, stop_at_pause=False):
    return pause_vote.around_take_inputs(
        type(state).take_inputs, state, received, stop_at_pause=stop_at_pause
    )


def _may_launch(state):
    return pause_vote.around_may_launch(type(state).may_launch, state)


def test_without_a_vote_sglang_takes_and_launches_as_it_would(pause_state, monkeypatch):
    monkeypatch.setattr(pause_vote, "pause_needs_vote", lambda: False)
    own = type(pause_state)()
    work, pause = object(), _Pause()
    for stop_at_pause in (False, True):
        for state in (pause_state, own):
            state.resume()
            state._held_inputs.clear()
        assert _take(
            pause_state, [work, pause, work], stop_at_pause=stop_at_pause
        ) == own.take_inputs([work, pause, work], stop_at_pause=stop_at_pause)
        assert _may_launch(pause_state) == own.may_launch()
        # No gather agrees without a vote: the held pause waits for its caller.
        pause_vote.release_held_pause(pause_state)
        assert _take(pause_state, [], stop_at_pause=stop_at_pause) == (
            own.take_inputs([], stop_at_pause=stop_at_pause)
        )


def test_a_pause_that_finds_the_engine_running_waits_for_the_vote(pause_state):
    work, pause, later = object(), _Pause(), object()
    assert _take(pause_state, [work, pause, later]) == [work]
    assert pause_state.holds_inputs()
    # The loop keeps launching, so its gathers carry the vote.
    assert _may_launch(pause_state)
    assert _take(pause_state, []) == []
    pause_vote.release_held_pause(pause_state)
    # Agreed: no new batch, so no rank gathers again before it pauses.
    assert not _may_launch(pause_state)
    assert _take(pause_state, []) == [pause, later]
    assert not pause_state.holds_inputs()


def test_a_pause_reaching_a_paused_engine_goes_through_with_its_continue(
    pause_state,
):
    # Held, it would keep the continue behind it on a rank that never votes.
    pause_state.pause()
    inputs = [_Pause(), object(), _Continue()]
    assert _take(pause_state, inputs) == inputs
    assert not pause_state.holds_inputs()


def test_a_pause_after_a_continue_in_one_receive_is_held(pause_state):
    # Dispatched with the continue, it would pause this rank again without a
    # vote, while a peer that took the continue alone resumes into the gather.
    pause_state.pause()
    resume, pause = _Continue(), _Pause()
    assert _take(pause_state, [resume, pause]) == [resume]
    assert pause_state.holds_inputs()
    # Until the scheduler applies the continue, a paused engine launches nothing.
    assert not _may_launch(pause_state)


def test_an_agreement_lets_only_the_held_pause_through_once(pause_state):
    # An agreement reached while this rank held nothing releases no later pause.
    pause_vote.release_held_pause(pause_state)
    first, second = _Pause(), _Pause()
    after = [object(), _Continue()]
    assert _take(pause_state, [first, *after, second]) == []
    pause_vote.release_held_pause(pause_state)
    assert _take(pause_state, []) == [first, *after]
    # The agreement is spent: the next pause waits for a vote of its own.
    assert _take(pause_state, []) == []
    assert pause_state.holds_inputs()
    assert _may_launch(pause_state)


def test_an_agreed_pause_still_waits_for_a_stage_to_drain(pause_state):
    # A pipeline stage holds a pause while a micro-batch is in flight.
    pause = _Pause()
    assert _take(pause_state, [pause], stop_at_pause=True) == []
    pause_vote.release_held_pause(pause_state)
    assert _take(pause_state, [], stop_at_pause=True) == []
    assert not _may_launch(pause_state)
    assert _take(pause_state, [], stop_at_pause=False) == [pause]


def _row(*columns):
    return torch.tensor(columns, dtype=torch.int64)


def _built(hook, device):
    """The row ``hook`` returns around a builder whose row ends in 9, and
    the device the builder was asked for."""
    asked = []

    def build(info, device, dtype=torch.int64):
        asked.append(device)
        return torch.tensor([5, 6, 9], dtype=dtype, device=device)

    return hook(build, object(), device=device), asked


def test_outside_a_vote_the_rows_are_sglangs():
    for hook in (pause_vote.around_local_row, pause_vote.around_fallback_row):
        row, asked = _built(hook, "meta")
        assert asked == ["meta"] and row.shape == (3,)


@pytest.mark.parametrize("holds", [False, True])
def test_in_a_vote_each_row_carries_it_before_its_last_column(holds):
    token = pause_vote._VOTE.set(pause_vote.PauseVote(holds))
    try:
        local, asked = _built(pause_vote.around_local_row, "cpu")
        fallback, _ = _built(pause_vote.around_fallback_row, "cpu")
        moved, moved_asked = _built(pause_vote.around_local_row, "meta")
    finally:
        pause_vote._VOTE.reset(token)
    assert local.tolist() == [5, 6, int(holds), 9] and asked == ["cpu"]
    # An inactive slot holds up no pause.
    assert fallback.tolist() == [5, 6, 1, 9]
    # Built on the host, then moved once to the gather's device.
    assert moved_asked == ["cpu"] and moved.device.type == "meta"


def _agreed(rows):
    vote = pause_vote.PauseVote(True)
    token = pause_vote._VOTE.set(vote)
    try:
        info = types.SimpleNamespace(tp0_info_cpu=torch.stack(rows))
        pause_vote.after_all_gather(None, info, device="cpu", group=None)
    finally:
        pause_vote._VOTE.reset(token)
    return vote.all


def test_a_gather_agrees_once_every_dp_rank_holds_a_pause():
    assert _agreed([_row(5, 1, 0), _row(5, 1, 0)])
    assert not _agreed([_row(5, 1, 0), _row(5, 0, 0)])
    # The leading rank of each DP group is read; departure_pending is not.
    assert not _agreed([_row(5, 1, 1), _row(5, 0, 1)])


def test_outside_a_vote_a_gather_reads_nothing():
    pause_vote.after_all_gather(None, object(), device="cpu", group=None)


def test_a_gather_that_agrees_releases_its_scheduler_s_held_pause(
    pause_state,
):
    pause = _Pause()
    assert _take(pause_state, [pause]) == []
    adapter = types.SimpleNamespace()
    scheduler = types.SimpleNamespace(dp_attn_adapter=adapter, pause_state=pause_state)
    pause_vote.after_init_dp_attn_adapter(None, scheduler)

    def gather(adapter, local_batch, *, every_rank_holds):
        local, _ = _built(pause_vote.around_local_row, "cpu")
        peer = local.clone()
        peer[pause_vote.VOTE_COLUMN] = int(every_rank_holds)
        pause_vote.after_all_gather(
            None, types.SimpleNamespace(tp0_info_cpu=torch.stack([local, peer]))
        )
        return local_batch

    batch = object()
    for every_rank_holds in (False, True):
        assert (
            pause_vote.around_prepare_mlp_sync_batch(
                gather, adapter, batch, every_rank_holds=every_rank_holds
            )
            is batch
        )
        assert _may_launch(pause_state) is not every_rank_holds
    assert _take(pause_state, []) == [pause]


def _gather_without_a_vote(adapter):
    assert pause_vote._VOTE.get() is None
    return "batch"


def test_without_a_vote_a_gather_carries_none(pause_state, monkeypatch):
    adapter = types.SimpleNamespace()
    scheduler = types.SimpleNamespace(dp_attn_adapter=adapter, pause_state=pause_state)
    pause_vote.after_init_dp_attn_adapter(None, scheduler)
    monkeypatch.setattr(pause_vote, "pause_needs_vote", lambda: False)
    assert (
        pause_vote.around_prepare_mlp_sync_batch(_gather_without_a_vote, adapter)
        == "batch"
    )


def test_an_adapter_no_scheduler_built_carries_no_vote(pause_state):
    # SGLang's own tests gather through adapters they build themselves.
    assert (
        pause_vote.around_prepare_mlp_sync_batch(
            _gather_without_a_vote, types.SimpleNamespace()
        )
        == "batch"
    )


# Through SGLang: the poll on which each rank's own socket delivers the
# pause, and the steps each loop runs.
PAUSE_POLLS = (2, 4)
TOTAL_STEPS = 6
EVENT_LOOPS = (
    "event_loop_normal",
    "event_loop_overlap",
    "event_loop_normal_disagg_decode",
    "event_loop_overlap_disagg_decode",
    "event_loop_normal_disagg_prefill",
    "event_loop_overlap_disagg_prefill",
    "event_loop_pp",
    "event_loop_pp_disagg_decode",
    "event_loop_pp_disagg_prefill",
)


def _rank(rank: int, directory: Path) -> dict:
    """One attention-DP group's leader: install the adapter's hooks, join
    the Gloo group, run every event loop; the step each paused after."""
    import datetime
    import time
    from contextlib import suppress
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import torch.distributed as dist

    from compiler_adapter import plugin
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.environ import envs
    from sglang.srt.managers.io_struct import (
        ContinueGenerationReqInput,
        PauseGenerationReqInput,
    )
    from sglang.srt.managers.schedule_batch import NextBatchPlan
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components import dp_attn
    from sglang.srt.managers.scheduler_components.inflight_steps import (
        InflightSteps,
    )
    from sglang.srt.managers.scheduler_components.pause_state import PauseState
    from sglang.srt.managers.scheduler_components.request_list import (
        IndexedReqList,
        ListKind,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    plugin.install()
    HookRegistry.apply_hooks()
    publish(ServerArgs(model_path="dummy"), role="test")
    dist.init_process_group(
        "gloo",
        init_method=(directory / "gloo-init").as_uri(),
        rank=rank,
        world_size=2,
        # Bounds the wait of a rank whose peer stopped gathering.
        timeout=datetime.timedelta(seconds=30),
    )

    class Exit(Exception):
        """Ends a pipeline loop, which has no exit check of its own."""

    class Socket:
        """This group's leader's socket under local control broadcast: an
        in-place pause on its own poll, then the continue once every group
        is paused, as a controller that waits for each group's ack."""

        def __init__(self, pause_state, loop_name):
            self.pause_state = pause_state
            self.loop_name = loop_name
            self.polls = 0
            self.resumed = False
            self.deadline = time.monotonic() + 30

        def recv_requests(self, local_reqs=None):
            self.polls += 1
            if self.polls == PAUSE_POLLS[rank]:
                return [PauseGenerationReqInput(mode="in_place")]
            if self.pause_state.paused and not self.resumed:
                if all(
                    _paused_file(directory, self.loop_name, r).exists() for r in (0, 1)
                ):
                    self.resumed = True
                    return [ContinueGenerationReqInput(torch_empty_cache=False)]
                assert time.monotonic() < self.deadline, "a DP group never paused"
                time.sleep(0.001)
            return []

    def decode_batch():
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 1,
            spec_info=None,
            reqs=[SimpleNamespace(rid="req-0", seqlen=1)],
            seq_lens_cpu=torch.ones(1, dtype=torch.int64),
            dp_balance_stats=None,
            return_logprob=False,
            forward_iter=0,
        )
        batch.copy = lambda: batch
        return batch

    parallel = SimpleNamespace(
        attn_dp_enabled=True,
        enable_dp_attention_local_control_broadcast=True,
        num_dp_ranks=2,
        attn_dp_size=2,
        attn_tp_size=1,
        attn_cp_size=1,
        dwdp_size=1,
        pp_rank=0,
        pp_async_batch_depth=0,
        attn_tp_rank=0,
        attn_cp_rank=0,
        tp_group=SimpleNamespace(
            device_group=dist.group.WORLD,
            cpu_group=dist.group.WORLD,
            device="cpu",
            active_ranks_cpu=torch.ones(2, dtype=torch.int64),
        ),
    )
    tbo = MagicMock()
    tbo.prepare_all_gather.return_value = (True, ForwardMode.DECODE.value)
    tbo.compute_output.return_value = (None, ForwardMode.DECODE)

    def leader(loop_name, progress):
        """A scheduler whose event loop, intake, pause handling and MLP-sync
        gather are real, running a batch that never ends."""
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.pause_state = PauseState()
        scheduler.request_receiver = Socket(scheduler.pause_state, loop_name)
        scheduler.gracefully_exit = False
        scheduler.require_mlp_sync = True
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                prefill_cuda_graph_runner=None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=object(),
            )
        )
        scheduler.req_to_token_pool = None
        scheduler.token_to_kv_pool_allocator = None
        scheduler.tree_cache = None
        scheduler.weight_updater = SimpleNamespace(offload_tags=set())
        scheduler.model_config = None
        scheduler.rust_server = None
        scheduler.gc_controller = SimpleNamespace(full_gc_vote_callbacks=dict)
        scheduler.init_dp_attn_adapter()
        scheduler.uocr_runtime = None
        scheduler.metrics_reporter = MagicMock()
        scheduler.invariant_checker = MagicMock()
        scheduler.inflight_steps = InflightSteps()
        scheduler.running_batch = None
        scheduler.last_batch = None
        scheduler.is_generation = True
        scheduler._war_barrier_enabled = False
        scheduler.tick_elastic_scale = lambda: None
        scheduler._poll_timeout_aborts = lambda: []
        scheduler._record_scheduler_state_for_paused_engine = lambda: None
        scheduler.should_process_last_batch_early = lambda last_batch: False
        scheduler.process_batch_result = lambda batch, result: None
        scheduler.on_idle = lambda: None

        def increment_scheduler_iterations():
            if scheduler.gracefully_exit:
                raise Exit

        def process_input_requests(reqs):
            for req in reqs:
                if isinstance(req, PauseGenerationReqInput):
                    assert progress["unprocessed"] == 0, "paused mid micro-batch"
                    scheduler.pause_generation(req)
                    progress["paused_after"].append(progress["steps"])
                    _paused_file(directory, loop_name, rank).touch()
                else:
                    scheduler.continue_generation(req)

        def get_next_batch_to_run(running_batch, last_batch=None, **kwargs):
            batch = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(
                decode_batch()
            )
            return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

        def run_batch(batch, *args, **kwargs):
            progress["steps"] += 1
            scheduler.gracefully_exit = progress["steps"] == TOTAL_STEPS

        def launch_micro_batch(mb_id, batch, *forward_inputs):
            run_batch(batch)
            progress["unprocessed"] += 1
            return None, None

        def process_micro_batch_result(batch, result):
            progress["unprocessed"] -= 1

        scheduler.increment_scheduler_iterations = increment_scheduler_iterations
        scheduler.process_input_requests = process_input_requests
        scheduler.get_next_batch_to_run = get_next_batch_to_run
        scheduler.get_next_disagg_decode_batch_to_run = get_next_batch_to_run
        scheduler.get_next_disagg_prefill_batch_to_run = get_next_batch_to_run
        scheduler.run_batch = run_batch
        # The PD loops' queues, all empty.
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.enable_staging = False
        scheduler.waiting_queue = []
        scheduler.dp_tp_group = SimpleNamespace(world_size=1)
        scheduler.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )
        scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
            queue=[],
            prefetch_prefill_dp_rank_queries=lambda: None,
            enqueue_held_rebootstrap=lambda: None,
        )
        scheduler.disagg_decode_transfer_queue = SimpleNamespace(
            queue=[], staging_handler=None
        )
        scheduler.process_decode_queue = lambda defer_prealloc=False: False
        scheduler.forward_ct = 0
        scheduler._flush_staging_scatters = lambda: None
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            move_bootstrapped=lambda waiting_queue: []
        )
        scheduler.disagg_prefill_transfer_queue = []
        scheduler.process_disagg_prefill_transfer_queue = lambda: None
        # The last of two pipeline stages: its socket stands for the relay
        # from the previous stage, which delivers each group's inputs on that
        # group's own pass.
        scheduler.pp_group = SimpleNamespace(
            is_first_rank=False,
            is_last_rank=True,
            # Two ranks, for the stages' agreement a PD prefill loop opens with.
            cpu_group=dist.group.WORLD,
        )
        scheduler._pp_pd_early_send_enabled = lambda: False
        scheduler._pp_launch_batch = launch_micro_batch
        scheduler._pp_recv_proxy_tensors = lambda: None
        scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = (
            lambda next_first_rank_mb_id, next_mb_id: (
                None,
                None,
                SimpleNamespace(synchronize=lambda: None),
            )
        )
        scheduler._pp_process_batch_result = process_micro_batch_result
        scheduler.process_bootstrapped_queue = lambda: None
        scheduler.process_pending_chunked_abort = lambda: None
        scheduler.process_prefill_chunk = lambda last_batch, running_batch, **_: None
        scheduler.enable_unified_cache_external_linker = False
        scheduler._process_hicache_events = lambda: None
        scheduler.get_new_batch_prefill = lambda running_batch: NextBatchPlan(
            batch_to_run=decode_batch(), running_batch=running_batch
        )
        scheduler._pp_pd_get_retract_ids = lambda mb_id: None
        scheduler._pp_pd_get_prealloc_ids = lambda: None
        scheduler._pp_pd_get_decode_transferred_ids = lambda: None
        return scheduler

    seen = {}
    try:
        for loop_name in EVENT_LOOPS:
            # A pipeline loop runs as the last of two stages.
            parallel.pp_size = 2 if "_pp" in loop_name else 1
            parallel.pp_rank = parallel.pp_size - 1
            mode = (
                DisaggregationMode.DECODE
                if "decode" in loop_name
                else DisaggregationMode.PREFILL
                if "prefill" in loop_name
                else DisaggregationMode.NULL
            )
            progress = {"steps": 0, "unprocessed": 0, "paused_after": []}
            with (
                patch.object(Scheduler, "disaggregation_mode", mode),
                envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                patch.object(dp_attn, "get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.managers.scheduler.get_parallel", return_value=parallel
                ),
                patch(
                    "sglang.srt.managers.scheduler_pp_mixin.get_parallel",
                    return_value=parallel,
                ),
                patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo),
                patch.object(dp_attn, "world_dp_gather_enabled", return_value=False),
                patch.object(dp_attn, "check_cuda_graph_backend", return_value=False),
                patch.object(dp_attn, "cuda_graph_fully_disabled", return_value=True),
                patch.object(dp_attn, "require_mlp_tp_gather", return_value=True),
                patch.object(
                    dp_attn,
                    "get_schedule",
                    return_value=SimpleNamespace(
                        disable_overlap_schedule=True, runs_ahead_of_forwards=False
                    ),
                ),
                suppress(Exit),
            ):
                getattr(leader(loop_name, progress), loop_name)()
            seen[loop_name] = {
                "steps": progress["steps"],
                "paused_after": progress["paused_after"],
            }
    finally:
        dist.destroy_process_group()
    return seen


def _paused_file(directory: Path, loop_name: str, rank: int) -> Path:
    return directory / f"paused-{loop_name}-{rank}"


def _two_ranks(tmp_path: Path) -> list[dict]:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(PYTHON)]))
    # Only the boot hooks: no engine control, no banked forward.
    for name in (
        "NEXUS_COMPILER_ENGINE_CONTROL_DIR",
        "NEXUS_COMPILER_BANKED_CANDIDATE",
    ):
        env.pop(name, None)
    ranks = [
        subprocess.Popen(
            [sys.executable, __file__, "rank", str(rank), str(tmp_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        for rank in (0, 1)
    ]
    try:
        outputs = [rank.communicate(timeout=600) for rank in ranks]
    finally:
        for rank in ranks:
            if rank.poll() is None:
                os.killpg(rank.pid, signal.SIGKILL)
    for rank, (out, err) in zip(ranks, outputs):
        if rank.returncode and "ModuleNotFoundError" in err:
            missing = err.strip().splitlines()[-1]
            if "No module named 'sglang" not in missing:
                pytest.skip(
                    f"SGLang's import dependencies are not installed: {missing}"
                )
        assert rank.returncode == 0, err[-4000:]
    return [json.loads(out.strip().splitlines()[-1]) for out, _ in outputs]


def test_dp_groups_whose_pauses_arrive_apart_pause_after_the_same_step(tmp_path):
    """Every event loop pauses both ranks after the step in which the later
    one took its pause, and runs all its steps; a pipeline stage pauses with
    no micro-batch in flight."""
    for seen in _two_ranks(tmp_path):
        assert list(seen) == list(EVENT_LOOPS)
        for loop_name, progress in seen.items():
            assert progress == {
                "steps": TOTAL_STEPS,
                "paused_after": [max(PAUSE_POLLS)],
            }, loop_name


if __name__ == "__main__" and sys.argv[1:2] == ["rank"]:
    try:
        print(json.dumps(_rank(int(sys.argv[2]), Path(sys.argv[3]))), flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    # Leave without finalizing: a Gloo worker still freeing the last gather's
    # work would wait for the GIL, and the finalizing main thread for it.
    os._exit(0)
