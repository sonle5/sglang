"""The adapter through SGLang's own control code, on two Gloo ranks.

nexus-compiler#722 (the user, 2026-12-16), after sgl-project/sglang#53817's
``test_forward_hot_reload_plugin.py``. The other tests drive the adapter
through stand-ins for SGLang, and ``test_sglang_source.py`` only resolves
names, so a change of meaning in what the adapter hooks would first show at
a GPU boot. Here each rank is a process of its own that loads
``compiler_adapter`` through SGLang's ``load_plugins()`` from the entry points
``pyproject.toml`` declares, runs the hook the adapter puts after
``Scheduler.__init__``, and sends the swap and the restore through the real
``Scheduler.handle_rpc_request``, ``HookRegistry``, ``RpcReqInput`` and
``RpcReqOutput``, and ``control_request_all_gather_object`` over a two-rank
Gloo group. The scheduler and model runner are autospecs of SGLang's
classes, so a method the adapter calls that they no longer have fails; a
recapture records the forward a decode CUDA graph would capture. The two
ranks are one TP group, as TP 2 or as attention DP 2 under local control
broadcast, where each rank is a DP shard of its own and the control gather
spans it alone (sonle5/nexus-compiler#823).

Run alone, a rank needs this fork's ``python/`` and ``compiler_adapter`` on
its path. Four modules SGLang's scheduler imports but its control path never
calls (``setproctitle``, ``blake3``, ``jsonschema``, ``referencing``) are
stubbed where the Python running it lacks them; without SGLang's other
import dependencies the tests skip.
"""

import datetime
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "python"
CANDIDATE = (
    "def forward(self, *args, **kwargs):\n"
    "    return self._compiler_baseline_forward(*args, **kwargs) + 1\n"
)
#: Module code that raises on rank 1 alone (sonle5/nexus-compiler#823).
RAISES_ON_RANK_1 = (
    "import torch.distributed\n"
    "\n"
    "if torch.distributed.get_rank() == 1:\n"
    "    raise RuntimeError('rank 1 cannot load this file')\n"
    "\n"
    "\n" + CANDIDATE
)
#: A second sentinel loaded straight over the first: 6 - 1 = 5.
SECOND = (
    "def forward(self, *args, **kwargs):\n"
    "    return self._compiler_baseline_forward(*args, **kwargs) - 1\n"
)
SECOND_RAISES_ON_RANK_1 = (
    "import torch.distributed\n"
    "\n"
    "if torch.distributed.get_rank() == 1:\n"
    "    raise RuntimeError('rank 1 cannot load this file')\n"
    "\n"
    "\n" + SECOND
)
#: Modules SGLang's scheduler imports that its control path never calls.
UNCALLED = ("setproctitle", "blake3", "jsonschema", "referencing")


def _usable() -> bool:
    try:
        import torch.distributed as dist
    except ImportError:
        return False
    return dist.is_available() and dist.is_gloo_available()


pytestmark = pytest.mark.skipif(
    not (PYTHON / "sglang" / "srt").is_dir() or not _usable(),
    reason="needs this fork's python/ beside compiler_adapter and torch with Gloo",
)


def _stub_uncalled() -> None:
    """A module for each of :data:`UNCALLED` this Python lacks, answering
    any name with another stub."""
    import importlib.machinery
    import importlib.util
    import types

    class Stub(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            value = Stub(f"{self.__name__}.{name}")
            value.__path__ = []
            setattr(self, name, value)
            return value

        def __call__(self, *args, **kwargs):
            return Stub(f"{self.__name__}()")

        def __mro_entries__(self, bases):
            return (object,)

    for name in UNCALLED:
        if importlib.util.find_spec(name) is None:
            stub = Stub(name)
            stub.__path__ = []
            stub.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = stub


class _Graph:
    """A decode CUDA graph owner: what the forward bound at its capture
    returns for 2.0, as a replay would."""

    def __init__(self, model):
        self.backend = type("Backend", (), {"cleanup": lambda _: None})()
        self.captured = model.forward

    def replay(self) -> float:
        import torch

        return float(self.captured(torch.tensor([[2.0]])).item())


def _entry_points(group: str) -> list:
    """The entry points ``pyproject.toml`` declares under ``group``, as an
    installed adapter's (read by hand: the serving image's Python 3.10 has
    no ``tomllib``)."""
    from importlib.metadata import EntryPoint

    lines = (ROOT / "compiler_adapter" / "pyproject.toml").read_text().splitlines()
    found = []
    for line in lines[lines.index(f'[project.entry-points."{group}"]') + 1 :]:
        if line.startswith("["):
            break
        if "=" in line:
            name, value = (part.strip().strip('"') for part in line.split("=", 1))
            found.append(EntryPoint(name=name, value=value, group=group))
    return found


def _rank(rank: int, directory: Path, scenario: str, layout: str) -> dict:
    """One rank: load the adapter as SGLang loads plugins, join the Gloo
    group, then run ``scenario``'s requests on ``layout``'s groups; returns
    what it saw."""
    from types import SimpleNamespace
    from unittest.mock import create_autospec, patch

    _stub_uncalled()
    os.environ["NEXUS_COMPILER_ENGINE_CONTROL_DIR"] = str(directory / "control")
    os.environ["NEXUS_COMPILER_ENGINE_CONTROL_MODULES"] = "sglang.srt.models"
    (directory / "control").mkdir(exist_ok=True)

    import torch
    import torch.distributed as dist

    from sglang.srt.managers.io_struct import RpcReqInput, RpcReqOutput
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.plugins import GENERAL_PLUGINS_GROUP, load_plugins
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.runtime_context import get_context, get_parallel

    entry_points = _entry_points(GENERAL_PLUGINS_GROUP)
    dist.init_process_group(
        backend="gloo",
        init_method=(directory / "gloo-init").as_uri(),
        rank=rank,
        world_size=2,
        # A peer that died fails this rank's next gather within a minute.
        timeout=datetime.timedelta(seconds=60),
    )
    group = SimpleNamespace(
        world_size=2, cpu_group=dist.group.WORLD, first_rank=0, rank_in_group=rank
    )
    # Attention DP 2 under local control broadcast: each rank is a DP shard
    # of its own, whose attention-TP and attention-CP groups hold it alone,
    # while the TP group holds both (sonle5/nexus-compiler#823). A one-rank
    # group runs no collective; a placeholder stands for its Gloo group.
    alone = SimpleNamespace(
        world_size=1, cpu_group=object(), first_rank=rank, rank_in_group=0
    )
    layouts = {
        "tp": {},
        "attention_dp": dict(
            attn_tp_rank=0,
            attn_dp_rank=rank,
            attn_cp_rank=0,
            num_dp_ranks=2,
            attn_tp_group=alone,
            attn_cp_group=alone,
            attn_tp_size=1,
            attn_dp_size=2,
            attn_dp_enabled=True,
            enable_dp_attention_local_control_broadcast=True,
        ),
    }
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(3.0)
    runner = create_autospec(ModelRunner, instance=True)
    runner.model = model
    runner.device = "cpu"
    runner.eager_runner = eager = object()
    runner.prefill_cuda_graph_runner = eager
    runner.decode_cuda_graph_runner = _Graph(model)
    reject = {"next": False}

    def capture():
        if reject["next"]:
            reject["next"] = False
            raise RuntimeError("capture rejected")
        runner.decode_cuda_graph_runner = _Graph(model)

    runner.recapture_decode_cuda_graph.side_effect = capture
    seen = {}
    with (
        patch("sglang.srt.plugins.entry_points", return_value=entry_points),
        patch("sglang.srt.plugins._plugins_loaded", False),
        # The adapter's hook runs after SGLang's own __init__, which builds a
        # whole engine: here it builds nothing.
        patch.object(Scheduler, "__init__", lambda self, *args, **kwargs: None),
        patch.object(Scheduler, "handle_rpc_request", Scheduler.handle_rpc_request),
        get_context().override_server_args(tp_size=2),
        get_parallel().override(
            launch_world_size=2,
            launch_world_rank=rank,
            dp_rank=None,
            tp_rank=rank,
            attn_tp_rank=rank,
            num_dp_ranks=1,
            world_group=group,
            tp_group=group,
            attn_tp_group=group,
            tp_size=2,
            attn_tp_size=2,
            attn_dp_size=1,
            attn_dp_enabled=False,
            dp_size=1,
            pp_size=1,
            nnodes=1,
            enable_dp_attention_local_control_broadcast=False,
        ),
        get_parallel().override(**layouts[layout]),
    ):
        try:
            load_plugins()
            scheduler = create_autospec(Scheduler, instance=True)
            scheduler.tp_worker = SimpleNamespace(
                model_runner=runner, model_runner_list=[runner]
            )
            scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
            scheduler.draft_worker = None
            # The progress writer wraps these step-loop methods with
            # functools.wraps, which needs a real function's name; each
            # still calls its autospec, so a method SGLang dropped fails.
            for name in ("run_batch", "on_idle", "increment_scheduler_iterations"):
                spec = getattr(scheduler, name)

                def method(*args, _spec=spec, **kwargs):
                    return _spec(*args, **kwargs)

                method.__name__ = method.__qualname__ = name
                setattr(scheduler, name, method)
            Scheduler.__init__(scheduler)

            def rpc(**parameters) -> RpcReqOutput:
                request = RpcReqInput(
                    method="compiler_hot_reload", parameters=parameters
                )
                return Scheduler.handle_rpc_request(scheduler, request)

            candidate = directory / "control" / "candidate.py"
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()

            def graph():
                return runner.decode_cuda_graph_runner

            def served() -> float:
                """What the forward installed now returns for 2.0, eagerly."""
                return float(model.forward(torch.tensor([[2.0]])).item())

            if scenario == "swap_and_restore":
                out = rpc(
                    job="b1",
                    attempt="a1",
                    forward="candidate.py",
                    forward_sha256=digest,
                )
                seen["swap"] = (out.success, out.message, graph().replay())
                out = rpc(job="b1-restore", attempt="a2", restore=True)
                seen["restore"] = (out.success, out.message, graph().replay())
            elif scenario == "refused":
                out = rpc(
                    job="b1",
                    attempt="a1",
                    forward="candidate.py",
                    forward_sha256="0" * 64,
                )
                seen["digest"] = (out.success, out.message, graph().replay())
                reject["next"] = rank == 1
                out = rpc(
                    job="b2",
                    attempt="a2",
                    forward="candidate.py",
                    forward_sha256=digest,
                )
                seen["rejected"] = (out.success, out.message, graph().replay())
                out = rpc(
                    job="b3",
                    attempt="a3",
                    forward="candidate.py",
                    forward_sha256=digest,
                )
                seen["again"] = (out.success, out.message, graph().replay())
            elif scenario == "load_fails_on_rank_1":
                failing = directory / "control" / "raises_on_rank_1.py"
                out = rpc(
                    job="b1",
                    attempt="a1",
                    forward=failing.name,
                    forward_sha256=hashlib.sha256(failing.read_bytes()).hexdigest(),
                )
                seen["refused"] = (out.success, out.message, graph().replay(), served())
                out = rpc(
                    job="b2",
                    attempt="a2",
                    forward="candidate.py",
                    forward_sha256=digest,
                )
                seen["again"] = (out.success, out.message, graph().replay(), served())
            elif scenario == "replace":
                second = directory / "control" / "second.py"
                second_digest = hashlib.sha256(second.read_bytes()).hexdigest()
                out = rpc(
                    job="n1",
                    attempt="a1",
                    forward="candidate.py",
                    forward_sha256=digest,
                )
                seen["first"] = (out.success, out.message, graph().replay(), served())
                out = rpc(
                    job="n2",
                    attempt="a2",
                    forward=second.name,
                    forward_sha256=second_digest,
                )
                seen["second"] = (out.success, out.message, graph().replay(), served())
                out = rpc(job="n3", attempt="a3", restore=True)
                seen["restore"] = (out.success, out.message, graph().replay(), served())
            elif scenario == "replace_fails_on_rank_1":
                failing = directory / "control" / "second_raises_on_rank_1.py"
                out = rpc(
                    job="n1",
                    attempt="a1",
                    forward="candidate.py",
                    forward_sha256=digest,
                )
                seen["first"] = (out.success, out.message, graph().replay(), served())
                out = rpc(
                    job="n2",
                    attempt="a2",
                    forward=failing.name,
                    forward_sha256=hashlib.sha256(failing.read_bytes()).hexdigest(),
                )
                seen["refused"] = (out.success, out.message, graph().replay(), served())
                out = rpc(
                    job="n3",
                    attempt="a3",
                    forward="candidate.py",
                    forward_sha256=digest,
                )
                seen["again"] = (out.success, out.message, graph().replay(), served())
                out = rpc(job="n4", attempt="a4", restore=True)
                seen["restore"] = (out.success, out.message, graph().replay(), served())
        finally:
            HookRegistry.reset()
            dist.destroy_process_group()
    return seen


def _two_ranks(tmp_path: Path, scenario: str, layout: str = "tp") -> list[dict]:
    (tmp_path / "control").mkdir()
    (tmp_path / "control" / "candidate.py").write_text(CANDIDATE)
    (tmp_path / "control" / "raises_on_rank_1.py").write_text(RAISES_ON_RANK_1)
    (tmp_path / "control" / "second.py").write_text(SECOND)
    (tmp_path / "control" / "second_raises_on_rank_1.py").write_text(
        SECOND_RAISES_ON_RANK_1
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(PYTHON)]))
    ranks = [
        subprocess.Popen(
            [
                sys.executable,
                __file__,
                "engine",
                str(rank),
                str(tmp_path),
                scenario,
                layout,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        for rank in (0, 1)
    ]
    try:
        outputs = [rank.communicate(timeout=300) for rank in ranks]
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


def test_a_swap_and_its_restore_go_through_sglang_s_control_plane(tmp_path):
    """Each rank serves the candidate after the swap (7) and the boot
    forward after the restore (6)."""
    for seen in _two_ranks(tmp_path, "swap_and_restore"):
        assert seen["swap"] == [True, "", 7.0]
        assert seen["restore"] == [True, "", 6.0]


def test_a_refused_swap_leaves_every_rank_on_its_forward(tmp_path):
    """A file that does not match its digest is refused on every rank; a
    capture rejected on rank 1 alone is rolled back on both
    (nexus-compiler#722); the next swap serves the candidate."""
    for seen in _two_ranks(tmp_path, "refused"):
        assert seen["digest"][0] is False and "forward source is" in seen["digest"][1]
        assert seen["digest"][2] == 6.0
        assert (
            seen["rejected"][0] is False and "capture rejected" in seen["rejected"][1]
        )
        assert seen["rejected"][2] == 6.0
        assert seen["again"] == [True, "", 7.0]


@pytest.mark.parametrize("layout", ["tp", "attention_dp"])
def test_a_file_that_fails_to_load_on_one_rank_is_refused_on_every_rank(
    tmp_path, layout
):
    """Module code that raises on rank 1 alone is refused on both ranks,
    which keep the boot forward (6); the next swap serves the candidate on
    both (7). Under attention DP 2 with local control broadcast each rank
    is a DP shard of its own, and SGLang's control gather spans one shard:
    agreeing over it, rank 0 recaptured the swap rank 1 refused
    (sonle5/nexus-compiler#823)."""
    for seen in _two_ranks(tmp_path, "load_fails_on_rank_1", layout):
        success, message, replayed, served = seen["refused"]
        assert success is False and "forward exec failed" in message, message
        assert (replayed, served) == (6.0, 6.0)
        assert seen["again"] == [True, "", 7.0, 7.0]


@pytest.mark.parametrize("layout", ["tp", "attention_dp"])
def test_a_second_sentinel_replaces_the_first_in_one_request(tmp_path, layout):
    """A second sentinel loaded straight over the first changes both the
    replayed graph and the eager forward (7 -> 5) without a restore
    between them; the restore after it serves the boot forward (6)."""
    for seen in _two_ranks(tmp_path, "replace", layout):
        assert seen["first"] == [True, "", 7.0, 7.0]
        assert seen["second"] == [True, "", 5.0, 5.0]
        assert seen["restore"] == [True, "", 6.0, 6.0]


@pytest.mark.parametrize("layout", ["tp", "attention_dp"])
def test_a_replacement_that_fails_on_rank_1_rolls_back_to_the_boot_forward(
    tmp_path, layout
):
    """A second sentinel whose file raises on rank 1 alone is refused on
    every rank: the undo removed the first candidate, so both ranks
    recapture the boot forward's graphs (6), the next load serves the
    first candidate again (7), and its restore serves the boot forward."""
    for seen in _two_ranks(tmp_path, "replace_fails_on_rank_1", layout):
        assert seen["first"] == [True, "", 7.0, 7.0]
        success, message, replayed, served = seen["refused"]
        assert success is False and "forward exec failed" in message, message
        assert (replayed, served) == (6.0, 6.0)
        assert seen["again"] == [True, "", 7.0, 7.0]
        assert seen["restore"] == [True, "", 6.0, 6.0]


if __name__ == "__main__":
    if sys.argv[1] == "engine":
        # Each rank runs under a parent of its own, as a scheduler does under
        # its engine: the adapter stops an engine by signalling its rank's
        # parent, which must never be the test runner.
        rank = subprocess.run([sys.executable, __file__, "rank", *sys.argv[2:]])
        sys.exit(rank.returncode)
    print(
        json.dumps(_rank(int(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])),
        flush=True,
    )
    # Past its answer a rank can hang in the Gloo process group's teardown
    # at interpreter exit, with no Python frame left; leave at once.
    os._exit(0)
