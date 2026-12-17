"""The profiler attach route (sonle5/nexus-compiler#643 G36): a bounded
external tool on each rank's own process, started by the rank's poller from
one request file, never by a control RPC.

The tool here is this Python writing what it was given, so each test reads
which process it was asked to attach to and where it was told to write.
"""

import asyncio
import ctypes
import ctypes.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from compiler_adapter import attach, constants

SCHEMA_FIELDS = {
    "schema_version",
    "attempt",
    "rank",
    "pid",
    "argv_index",
    "argv",
    "output_dir",
    "returncode",
    "ended",
    "seconds",
    "stdout",
    "stderr",
    "error",
}
WRITE = [
    sys.executable,
    "-c",
    "import sys, pathlib; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])",
    "{output_dir}/attached",
    "{pid} {duration_ms}",
]


def body(argv=WRITE, **changes):
    return {
        "argvs": [argv],
        "duration_ms": 50,
        "output_dir": "/evidence/profile/kr-j",
        **changes,
    }


@pytest.mark.parametrize(
    "bad, said",
    [
        ([], "JSON object"),
        (body(argvs=WRITE), "non-empty list"),
        (body(argvs=[]), "argvs must be"),
        (body(argv="rocprofv3 --attach {pid}"), "non-empty list"),
        (body(argv=[]), "non-empty list"),
        (body(argv=["rocprofv3", ""]), "non-empty list"),
        (body(argv=["rocprofv3", "--attach", "1234"]), "own process as {pid}"),
        (
            body(argvs=[WRITE, ["rocprofv3", "--attach", "1234"]]),
            "own process as {pid}",
        ),
        (body(argv=["rocprofv3", "--attach", "{pid}", "-d", "{host}"]), "{host}"),
        (body(duration_ms=0), "duration_ms"),
        (body(duration_ms=constants.ATTACH_MAX_MS + 1), "duration_ms"),
        (body(duration_ms=True), "duration_ms"),
        (body(duration_ms=50.0), "duration_ms"),
        (body(output_dir="evidence/x"), "absolute"),
        (body(output_dir="/evidence/../etc"), "absolute"),
        (body(attaches="yes"), "attaches must be true or false"),
    ],
)
def test_a_request_that_is_not_a_bounded_attach_to_the_rank_is_refused(bad, said):
    with pytest.raises(ValueError, match=said.replace("{", r"\{").replace("}", r"\}")):
        attach.parse_attach_request(bad)


def test_the_longest_attach_and_every_placeholder_are_accepted():
    parsed = attach.parse_attach_request(body(duration_ms=constants.ATTACH_MAX_MS))
    assert parsed == {
        "argvs": [WRITE],
        "duration_ms": constants.ATTACH_MAX_MS,
        "output_dir": "/evidence/profile/kr-j",
        "attaches": True,
    }
    assert attach.parse_attach_request(body(attaches=False))["attaches"] is False


def serve(control, ranks, request, **kwargs):
    return asyncio.run(
        attach.serve_attach(request, control, ranks, wait_seconds=0.02, **kwargs)
    )


def test_each_rank_runs_the_request_once_on_its_own_pid_and_dir(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    for rank in (0, 1):
        attach.start_attach_poller(control, rank, poll_seconds=0.02)
    answer, status = serve(control, 2, body(output_dir=str(out)))
    assert status == 200 and answer["success"] and answer["missing_ranks"] == []
    by_rank = {record["rank"]: record for record in answer["ranks"]}
    assert sorted(by_rank) == [0, 1]
    for rank, record in by_rank.items():
        assert record["pid"] == os.getpid() and record["returncode"] == 0
        assert record["output_dir"] == f"{out}/rank-{rank}" and not record["ended"]
        assert (out / f"rank-{rank}" / "attached").read_text() == f"{os.getpid()} 50"
    time.sleep(0.2)  # several more polls of the same request
    written = sorted((control / "control" / "attach").glob("*/rank-*.json"))
    assert len(written) == 2
    assert all(
        json.loads(path.read_text())["seconds"]
        == by_rank[int(path.stem[5:])]["seconds"]
        for path in written
    )


def test_a_second_attach_to_the_same_process_is_refused_and_it_keeps_serving(
    tmp_path,
):
    """sonle5/nexus-compiler#643 G36 trial v6: a second attach to the same
    processes hung both ranks. The rank refuses it, runs nothing for it,
    and its poller keeps serving: a request that only reads still runs."""
    control, out = tmp_path / "control", tmp_path / "out"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    first, status = serve(control, 1, body(output_dir=str(out / "first")))
    assert status == 200 and first["success"]
    second, status = serve(control, 1, body(output_dir=str(out / "second")))
    assert status == 200 and not second["success"]
    (record,) = second["ranks"]
    assert set(record) == SCHEMA_FIELDS
    assert record["error"] == constants.ATTACH_AGAIN_REFUSED
    assert record["returncode"] is None and not (out / "second").exists()
    read, status = serve(control, 1, body(output_dir=str(out / "read"), attaches=False))
    assert status == 200 and read["success"]
    assert (out / "read" / "rank-0" / "attached").exists()


def test_a_request_from_before_the_poller_started_never_runs(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    directory = attach.attach_dir(control)
    directory.mkdir(parents=True)
    (directory / "request.json").write_text(
        json.dumps(
            {
                "attempt": "old",
                **body(output_dir=str(out)),
                "written_at": time.time() - 5,
                "expires_at": time.time() + 600,
            }
        )
    )
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    time.sleep(0.3)
    assert not (directory / "old").exists() and not out.exists()


def test_an_expired_request_never_runs(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    now = [1000.0]
    attach.start_attach_poller(control, 0, poll_seconds=0.02, clock=lambda: now[0])
    now[0] = 1002.0  # expired before the poller can read it
    directory = attach.attach_dir(control)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "request.json").write_text(
        json.dumps(
            {
                "attempt": "late",
                **body(output_dir=str(out)),
                "written_at": 1001.0,
                "expires_at": 1002.0,
            }
        )
    )
    time.sleep(0.3)
    assert not (directory / "late").exists() and not out.exists()


def test_a_tool_that_outlives_its_bound_is_ended_with_its_children(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    marker = tmp_path / "child-alive"
    # the tool starts a child that would write the marker after 3 s, then waits on it
    spawn = (
        f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', "
        f'\'import time, pathlib; time.sleep(3); pathlib.Path(r"{marker}").write_text("x")\']).wait()'
    )
    attach.start_attach_poller(control, 0, poll_seconds=0.02, grace_seconds=0.3)
    started = time.monotonic()
    answer, status = serve(
        control,
        1,
        body(argv=[sys.executable, "-c", spawn, "{pid}"], output_dir=str(out)),
        grace_seconds=0.3,
    )
    assert status == 200 and not answer["success"]
    record = answer["ranks"][0]
    assert record["ended"] and record["returncode"] != 0
    assert 0.3 <= record["seconds"] < 2.5 and time.monotonic() - started < 2.5
    time.sleep(3.5)
    assert not marker.exists()


def test_a_rank_with_no_answer_is_named_at_the_request_s_expiry(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    clock = time.time
    answer, status = serve(
        control, 2, body(output_dir=str(out)), grace_seconds=0.2, clock=clock
    )
    assert status == 504 and answer["missing_ranks"] == [1] and not answer["success"]
    assert [record["rank"] for record in answer["ranks"]] == [0]


def test_a_tool_that_cannot_start_is_recorded(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    answer, status = serve(
        control,
        1,
        body(argv=[str(tmp_path / "no-such-tool"), "{pid}"], output_dir=str(out)),
    )
    assert status == 200 and not answer["success"]
    record = answer["ranks"][0]
    assert set(record) == SCHEMA_FIELDS
    assert record["returncode"] is None and record["stdout"] == record["stderr"] == ""
    assert "FileNotFoundError" in record["error"]


def test_a_refused_request_writes_nothing(tmp_path):
    control = tmp_path / "control"
    answer, status = serve(control, 1, body(argv=["rocprofv3", "--attach", "1"]))
    assert status == 400 and "{pid}" in answer["error"]
    assert not (attach.attach_dir(control) / "request.json").exists()


def test_a_second_request_while_one_runs_is_409(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    sleep = [sys.executable, "-c", "import time; time.sleep(1)", "{pid}"]
    first = {}
    thread = threading.Thread(
        target=lambda: first.update(
            answer=serve(control, 1, body(argv=sleep, output_dir=str(out)))
        )
    )
    thread.start()
    time.sleep(0.3)
    answer, status = serve(control, 1, body(output_dir=str(out)))
    thread.join()
    assert status == 409 and "another attach" in answer["error"]
    assert first["answer"][1] == 200 and first["answer"][0]["success"]


def _stub_json_response(monkeypatch):
    """SGLang's ORJSONResponse, which the route answers with, as FastAPI's
    JSONResponse."""
    from fastapi.responses import JSONResponse

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.utils.json_response",
        types.SimpleNamespace(ORJSONResponse=JSONResponse),
    )


def test_the_route_is_admin_only_and_answers_the_attach(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    levels = {}
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.utils.auth",
        types.SimpleNamespace(
            AUTH_LEVELS=levels,
            AuthLevel=types.SimpleNamespace(ADMIN_FORCE="admin_force"),
        ),
    )
    _stub_json_response(monkeypatch)
    app = FastAPI()
    attach.mount_attach_route(app, tmp_path / "control", 1)
    attach.mount_attach_route(app, tmp_path / "control", 1)
    assert levels == {constants.ATTACH_ROUTE: "admin_force"}
    assert [
        route.path for route in app.routes if route.path == constants.ATTACH_ROUTE
    ] == [constants.ATTACH_ROUTE]
    attach.start_attach_poller(tmp_path / "control", 0, poll_seconds=0.02)
    answer = TestClient(app).post(
        constants.ATTACH_ROUTE, json=body(output_dir=str(tmp_path / "out"))
    )
    assert answer.status_code == 200 and answer.json()["success"]
    assert answer.json()["ranks"][0]["pid"] == os.getpid()


def test_rank_k_runs_argv_k_mod_their_count(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    other = [*WRITE[:-1], "other {pid}"]
    for rank in (0, 1, 2):
        attach.start_attach_poller(control, rank, poll_seconds=0.02)
    answer, status = serve(
        control, 3, {**body(output_dir=str(out)), "argvs": [WRITE, other]}
    )
    assert status == 200 and answer["success"]
    assert {record["rank"]: record["argv_index"] for record in answer["ranks"]} == {
        0: 0,
        1: 1,
        2: 0,
    }
    pid = os.getpid()
    assert [(out / f"rank-{rank}" / "attached").read_text() for rank in (0, 1, 2)] == [
        f"{pid} 50",
        f"other {pid}",
        f"{pid} 50",
    ]


def test_every_record_holds_every_schema_field(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    answer, status = serve(control, 1, body(output_dir=str(out)))
    assert status == 200 and set(answer["ranks"][0]) == SCHEMA_FIELDS
    assert answer["ranks"][0]["error"] is None


def test_a_request_the_rank_could_not_run_is_still_a_full_record(tmp_path, monkeypatch):
    control, out = tmp_path / "control", tmp_path / "out"

    def broken(*args, **kwargs):
        raise KeyError("argvs")

    monkeypatch.setattr(attach, "run_attach", broken)
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    answer, status = serve(control, 1, body(output_dir=str(out)))
    record = answer["ranks"][0]
    assert status == 200 and not answer["success"]
    assert set(record) == SCHEMA_FIELDS and record["error"] == "KeyError: 'argvs'"
    assert record["stdout"] == "" and record["returncode"] is None


def test_a_helper_outliving_the_kill_never_stalls_the_rank(tmp_path):
    """The tool starts a helper in a session of its own, outside the group
    the rank ends, which keeps the tool's stdout and stderr open: the rank
    writes its record within its bounds, with what the tool printed, and
    runs the next request."""
    control, out = tmp_path / "control", tmp_path / "out"
    helper = tmp_path / "helper.pid"
    escape = (
        f"import os, subprocess, sys, time; child = subprocess.Popen([sys.executable, '-c', "
        f"'import time; time.sleep(30)'], start_new_session=True); "
        f"open(r'{helper}', 'w').write(str(child.pid)); print('started', flush=True); "
        f"time.sleep(30)"
    )
    attach.start_attach_poller(
        control, 0, poll_seconds=0.02, grace_seconds=0.3, kill_wait_seconds=0.3
    )
    try:
        started = time.monotonic()
        answer, status = serve(
            control,
            1,
            body(argv=[sys.executable, "-c", escape, "{pid}"], output_dir=str(out)),
            grace_seconds=0.3,
        )
        assert status == 200 and answer["ranks"][0]["ended"]
        assert answer["ranks"][0]["stdout"] == "started\n"
        assert time.monotonic() - started < 5
        # the rank's poller still runs (a read: a second attach is refused)
        answer, status = serve(control, 1, body(output_dir=str(out), attaches=False))
        assert status == 200 and answer["success"]
    finally:
        if helper.exists():
            os.kill(int(helper.read_text()), signal.SIGKILL)


def test_a_rank_whose_record_is_gone_when_read_is_missing(tmp_path, monkeypatch):
    """Missing ranks are those whose record the answer could not read, in
    the same pass that reads the others: never a 200 that drops one."""
    control = tmp_path / "control"
    monkeypatch.setattr(
        attach.Path, "exists", lambda path: True
    )  # every record "there"
    answer, status = serve(
        control, 2, body(output_dir=str(tmp_path / "out")), grace_seconds=0.1
    )
    assert status == 504 and answer["missing_ranks"] == [0, 1]
    assert answer["ranks"] == [] and not answer["success"]


@pytest.mark.parametrize("payload", [[], "argvs", None, 7])
def test_the_route_answers_400_for_a_body_that_is_not_an_object(
    tmp_path, monkeypatch, payload
):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.utils.auth",
        types.SimpleNamespace(
            AUTH_LEVELS={}, AuthLevel=types.SimpleNamespace(ADMIN_FORCE="admin_force")
        ),
    )
    _stub_json_response(monkeypatch)
    app = FastAPI()
    attach.mount_attach_route(app, tmp_path / "control", 1)
    answer = TestClient(app).post(constants.ATTACH_ROUTE, json=payload)
    assert answer.status_code == 400 and "JSON object" in answer.json()["error"]


def test_the_tool_writes_to_files_in_its_dir_never_to_pipes_to_the_rank(tmp_path):
    """A profiler attached to the rank stops it while it works: a pipe the
    stopped rank could not drain would block the tool, and the rank with it."""
    control, out = tmp_path / "control", tmp_path / "out"
    probe = (
        "import os, stat, sys; print(stat.S_ISFIFO(os.fstat(1).st_mode), "
        "stat.S_ISFIFO(os.fstat(2).st_mode)); print('err', file=sys.stderr)"
    )
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    answer, status = serve(
        control,
        1,
        body(argv=[sys.executable, "-c", probe, "{pid}"], output_dir=str(out)),
    )
    record = answer["ranks"][0]
    assert status == 200 and record["stdout"] == "False False\n"
    assert record["stderr"] == "err\n"
    assert (out / "rank-0" / "attach.stdout").read_text() == "False False\n"
    assert (out / "rank-0" / "attach.stderr").read_text() == "err\n"


def test_a_long_output_is_kept_whole_and_its_tail_recorded(tmp_path):
    control, out = tmp_path / "control", tmp_path / "out"
    noisy = "import sys; sys.stdout.write(''.join(f'{i:07d}' for i in range(150000)))"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    answer, status = serve(
        control,
        1,
        body(argv=[sys.executable, "-c", noisy, "{pid}"], output_dir=str(out)),
    )
    written = (out / "rank-0" / "attach.stdout").read_text()
    assert status == 200 and len(written) == 7 * 150000
    assert answer["ranks"][0]["stdout"] == written[-attach.TAIL_CHARS :]


#: The fixed path the step links to core's tree; each test moves it into its
#: own tmp_path, so no test touches /opt.
CORE_LINK = "/opt/rocm-sdk-core"


def _one_tree_step(link) -> str:
    """The recipe's RUN that gives core what an attached profiler needs, its
    fixed path moved to ``link``."""
    text = (Path(__file__).parent.parent / "Containerfile").read_text()
    start = text.index("RUN core=")
    end = start
    while text[end : text.index("\n", end)].endswith("\\"):
        end = text.index("\n", end) + 1
    step = text[start + len("RUN ") : text.index("\n", end)].replace("\\\n", " ")
    assert step.count(CORE_LINK) == 3  # every use moved
    return step.replace(CORE_LINK, str(link))  # as Docker joins


#: devel's rocprof-attach, as the fake devel package holds it.
ATTACH_TOOL = "#!/usr/bin/env python3\n# devel's rocprof-attach\n"


def _run_step(site, files=(), link=None):
    """The step run for real against fake _rocm_sdk_core and _rocm_sdk_devel
    packages under ``site``, core's lib first given ``files``; devel's
    package and tool are written only where a test left none. Its fixed
    path goes to ``link``, by default ``site``/rocm-sdk-core."""
    lib = site / "_rocm_sdk_core" / "lib"
    lib.mkdir(parents=True, exist_ok=True)
    (lib.parent / "bin").mkdir(exist_ok=True)
    (lib.parent / "__init__.py").write_text("")
    devel = site / "_rocm_sdk_devel"
    (devel / "bin").mkdir(parents=True, exist_ok=True)
    for path, text in (
        (devel / "__init__.py", ""),
        (devel / "bin" / "rocprof-attach", ATTACH_TOOL),
    ):
        if not path.exists():
            path.write_text(text)
    for name in files:
        (lib / name).write_text(name)
    done = subprocess.run(
        ["sh", "-c", _one_tree_step(link or site / "rocm-sdk-core")],
        env={**os.environ, "PYTHONPATH": str(site)},
        capture_output=True,
        text=True,
    )
    return done.returncode, lib


NAMES = [
    "librocprofiler-sdk.so.1",
    "librocprofiler-sdk-attach.so.1",
    "librocprofiler-sdk-rocattach.so.1",
]


def test_the_image_gives_core_the_names_the_register_opens(tmp_path):
    """#643 G36 trial v4: core's rocprofiler-register opens the first two by
    bare name, and with core's .so.1 alone its search fell to devel's copy;
    rocprof-attach opens the third by its unversioned name."""
    code, lib = _run_step(tmp_path, NAMES)
    assert code == 0
    for name in (
        "librocprofiler-sdk",
        "librocprofiler-sdk-attach",
        "librocprofiler-sdk-rocattach",
    ):
        link = lib / f"{name}.so"
        assert link.is_symlink() and os.readlink(link) == f"{name}.so.1"
    assert _run_step(tmp_path)[0] == 0  # again on the same tree: a no-op
    assert os.readlink(lib / "librocprofiler-sdk.so") == "librocprofiler-sdk.so.1"


def test_the_step_fails_the_build_when_core_lacks_a_library(tmp_path):
    code, lib = _run_step(tmp_path, ["librocprofiler-sdk.so.1"])
    # no link left behind, a dangling one included
    assert code != 0 and not (lib / "librocprofiler-sdk-attach.so").is_symlink()


def test_a_name_core_has_for_another_file_fails_the_build_unreplaced(tmp_path):
    code, lib = _run_step(tmp_path, [*NAMES, "librocprofiler-sdk.so"])
    assert code != 0
    assert (lib / "librocprofiler-sdk.so").read_text() == "librocprofiler-sdk.so"


def test_a_step_with_no_core_package_fails_before_touching_any_lib(tmp_path):
    """If _rocm_sdk_core cannot be imported the step stops at once, never
    linking into another directory. A package that refuses its import
    shadows any real one this host has, so the step meets the failure
    whatever is installed."""
    mask = tmp_path / "mask" / "_rocm_sdk_core"
    mask.mkdir(parents=True)
    (mask / "__init__.py").write_text('raise ImportError("masked by the test")\n')
    work = tmp_path / "work"
    work.mkdir()
    done = subprocess.run(
        ["sh", "-c", f"cd {work} && " + _one_tree_step(tmp_path / "link")],
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path / "mask"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0 and "masked by the test" in done.stderr
    # nothing anywhere but the mask itself
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == [
        Path("mask"),
        Path("mask/_rocm_sdk_core"),
        Path("mask/_rocm_sdk_core/__init__.py"),
        Path("work"),
    ]


def test_a_library_core_holds_only_as_a_link_out_of_its_lib_fails_the_build(
    tmp_path,
):
    """One tree: each .so.1 must be core's own file. A base whose .so.1 is a
    link into another tree would pass the name check and keep two trees."""
    devel = tmp_path / "devel"
    devel.mkdir()
    (devel / "librocprofiler-sdk.so.1").write_text("devel")
    lib = tmp_path / "site" / "_rocm_sdk_core" / "lib"
    lib.mkdir(parents=True)
    (lib / "librocprofiler-sdk.so.1").symlink_to(devel / "librocprofiler-sdk.so.1")
    code, lib = _run_step(tmp_path / "site", NAMES[1:])
    assert code != 0 and not (lib / "librocprofiler-sdk.so").is_symlink()


def test_the_attach_tool_and_the_fixed_path_run_from_core(tmp_path):
    """#643 G36 trial v5: the attaching process's SDK hands the target its
    own path, so the tool runs from core: a copy of devel's rocprof-attach
    (the script roots itself at its own real path) and the fixed path
    naming core's tree."""
    code, lib = _run_step(tmp_path, NAMES)
    assert code == 0
    tool = lib.parent / "bin" / "rocprof-attach"
    assert not tool.is_symlink() and tool.read_text() == ATTACH_TOOL
    link = tmp_path / "rocm-sdk-core"
    assert link.is_symlink() and link.resolve() == lib.parent.resolve()
    assert _run_step(tmp_path)[0] == 0  # again on the same tree: a no-op
    assert tool.read_text() == ATTACH_TOOL and link.resolve() == lib.parent.resolve()


def test_an_attach_tool_core_has_that_is_not_devel_s_fails_the_build_unreplaced(
    tmp_path,
):
    tool = tmp_path / "_rocm_sdk_core" / "bin" / "rocprof-attach"
    tool.parent.mkdir(parents=True)
    tool.write_text("another build's tool\n")
    code, _ = _run_step(tmp_path, NAMES)
    assert code != 0 and tool.read_text() == "another build's tool\n"


def test_an_attach_tool_core_holds_as_a_link_fails_the_build(tmp_path):
    """A link to devel's script would root it at devel, as in trial v5."""
    devel_tool = tmp_path / "_rocm_sdk_devel" / "bin" / "rocprof-attach"
    devel_tool.parent.mkdir(parents=True)
    devel_tool.write_text(ATTACH_TOOL)
    tool = tmp_path / "_rocm_sdk_core" / "bin" / "rocprof-attach"
    tool.parent.mkdir(parents=True)
    tool.symlink_to(devel_tool)
    code, _ = _run_step(tmp_path, NAMES)
    assert code != 0 and tool.is_symlink()


def test_a_fixed_path_naming_another_tree_fails_the_build_unreplaced(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    link = tmp_path / "rocm-sdk-core"
    link.symlink_to(other)
    code, _ = _run_step(tmp_path, NAMES)
    assert code != 0 and link.resolve() == other.resolve()


def test_a_step_with_no_devel_package_fails_the_build_before_linking(tmp_path):
    """No devel package, no attach tool to copy: the build stops before
    touching core's lib. A package that refuses its import shadows any real
    one this host has."""
    mask = tmp_path / "_rocm_sdk_devel"
    mask.mkdir()
    (mask / "__init__.py").write_text('raise ImportError("masked by the test")\n')
    code, lib = _run_step(tmp_path, NAMES)
    assert code != 0
    assert sorted(path.name for path in lib.iterdir()) == sorted(NAMES)
    assert not (tmp_path / "rocm-sdk-core").exists()


#: libc, which every Python process has loaded: a call reaches it in-process.
LIBC = ctypes.util.find_library("c")


def call(function, *args, library=LIBC):
    return {"library": library, "function": function, "args": list(args)}


def calls_body(*calls, **changes):
    return {
        "calls": list(calls),
        "duration_ms": 50,
        "output_dir": "/evidence/profile/kr-c",
        **changes,
    }


@pytest.mark.parametrize(
    "bad, said",
    [
        ({**calls_body(call("getpid")), "argvs": [WRITE]}, "one of the two"),
        ({"duration_ms": 50, "output_dir": "/evidence/x"}, "one of the two"),
        (calls_body(), "non-empty list of calls"),
        (
            calls_body({"library": LIBC, "function": "getpid"}),
            "{library, function, args}",
        ),
        (calls_body(call("get pid")), "C identifier"),
        (calls_body(call("getpid", library="")), "non-empty string"),
        (calls_body(call("abs", 1.5)), "ints and strings"),
        (calls_body(call("abs", True)), "ints and strings"),
        (calls_body(call("strlen", "{duration_ms}")), "{duration_ms}"),
        (calls_body(call("getpid"), attaches=True), "never attaches"),
        (calls_body(call("getpid"), duration_ms=0), "duration_ms"),
    ],
)
def test_a_call_that_is_not_a_bounded_in_process_call_is_refused(bad, said):
    with pytest.raises(ValueError, match=said.replace("{", r"\{").replace("}", r"\}")):
        attach.parse_attach_request(bad)


def test_a_call_runs_in_the_rank_s_own_process_and_records_what_it_returned(
    tmp_path,
):
    """Each rank makes its call (rank k, call k mod their count) in its own
    process, with its string args' placeholders filled, and records the int
    the function returned; success is every call returning 0."""
    control, out = tmp_path / "control", tmp_path / "out"
    for rank in (0, 1):
        attach.start_attach_poller(control, rank, poll_seconds=0.02)
    answer, status = serve(
        control,
        2,
        calls_body(call("getpid"), call("strlen", "{output_dir}"), output_dir=str(out)),
    )
    by_rank = {record["rank"]: record for record in answer["ranks"]}
    assert status == 200 and set(by_rank[0]) == SCHEMA_FIELDS
    assert by_rank[0]["returncode"] == os.getpid()  # in-process: the rank's own pid
    assert by_rank[1]["returncode"] == len(f"{out}/rank-1")
    assert by_rank[1]["argv"] == [LIBC, "strlen", f"{out}/rank-1"]
    assert (out / "rank-0").is_dir() and not answer["success"]


def test_a_call_s_negative_int_is_recorded_negative(tmp_path):
    """A tool's call returns a C int, its failures negative (the window
    tool's -1 not ready): G36 probe 2 read -1 as 4294967295 when the call
    was read as a long long. Rank 0 calls atoi("-1"), rank 1 atoi("-3")."""
    control, out = tmp_path / "control", tmp_path / "out"
    for rank in (0, 1):
        attach.start_attach_poller(control, rank, poll_seconds=0.02)
    answer, status = serve(
        control,
        2,
        calls_body(call("atoi", "-1"), call("atoi", "-3"), output_dir=str(out)),
    )
    by_rank = {record["rank"]: record for record in answer["ranks"]}
    assert (by_rank[0]["returncode"], by_rank[1]["returncode"]) == (-1, -3)
    assert not answer["success"]


def test_a_call_is_read_as_a_c_int(tmp_path, monkeypatch):
    """Whatever the platform leaves in a register's upper half (macOS read
    the long long sign-extended, the engine's Linux zero-extended), a call
    is declared to return a C int."""
    declared = []
    real = attach.ctypes.CDLL

    class Library:
        def __init__(self, *args, **kwargs):
            self.library = real(*args, **kwargs)

        def __getattr__(self, name):
            function = getattr(self.library, name)
            declared.append(function)
            return function

    monkeypatch.setattr(attach.ctypes, "CDLL", Library)
    control = tmp_path / "control"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    serve(control, 1, calls_body(call("atoi", "-1"), output_dir=str(tmp_path / "out")))
    assert declared and all(function.restype is ctypes.c_int for function in declared)


def test_a_call_never_loads_a_library(tmp_path, monkeypatch):
    """A call reaches only a library its process already loaded
    (RTLD_NOLOAD): one it has not loaded is the call's error, and nothing
    is loaded for it."""
    modes, real = [], ctypes.CDLL
    monkeypatch.setattr(
        attach.ctypes,
        "CDLL",
        lambda name, mode=0: (modes.append(mode), real(name, mode=mode))[1],
    )
    control = tmp_path / "control"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    answer, status = serve(
        control,
        1,
        calls_body(
            call("nothing", library="libno_such_kc_window.so"),
            output_dir=str(tmp_path / "a"),
        ),
    )
    (record,) = answer["ranks"]
    assert status == 200 and record["returncode"] is None
    assert "this process has not loaded libno_such_kc_window.so" in record["error"]
    answer, status = serve(
        control, 1, calls_body(call("getpid"), output_dir=str(tmp_path / "b"))
    )
    assert answer["ranks"][0]["returncode"] == os.getpid()
    assert len(modes) == 2 and all(mode & os.RTLD_NOLOAD for mode in modes)


def test_a_function_the_library_lacks_is_the_call_s_error(tmp_path):
    control = tmp_path / "control"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    answer, status = serve(
        control,
        1,
        calls_body(call("no_such_function_kc"), output_dir=str(tmp_path / "o")),
    )
    (record,) = answer["ranks"]
    assert status == 200 and record["returncode"] is None
    assert record["error"].startswith("AttributeError")


def test_a_call_that_outlives_its_bound_is_left_and_the_poller_goes_on(tmp_path):
    """A thread can't be ended: a call still running at its bound is left to
    finish, its record says so, and the next request runs."""
    control = tmp_path / "control"
    attach.start_attach_poller(control, 0, poll_seconds=0.02, grace_seconds=0.3)
    answer, status = serve(
        control,
        1,
        calls_body(call("sleep", 3), output_dir=str(tmp_path / "a")),
        grace_seconds=0.3,
    )
    (record,) = answer["ranks"]
    assert (
        record["ended"]
        and record["error"] == "the call did not return within its bound"
    )
    assert record["returncode"] is None and record["seconds"] < 2
    answer, status = serve(
        control,
        1,
        calls_body(call("getpid"), output_dir=str(tmp_path / "b")),
        grace_seconds=0.3,
    )
    assert status == 200 and answer["ranks"][0]["returncode"] == os.getpid()


def test_a_call_is_never_an_attach(tmp_path):
    """The attach-once guard counts attaches alone: a call runs before and
    after an attach, and an attach after calls is the process's first."""
    control, out = tmp_path / "control", tmp_path / "out"
    attach.start_attach_poller(control, 0, poll_seconds=0.02)
    first, _ = serve(control, 1, calls_body(call("getpid"), output_dir=str(out / "c1")))
    assert first["ranks"][0]["returncode"] == os.getpid()
    attached, _ = serve(control, 1, body(output_dir=str(out / "a")))
    assert attached["success"]
    again, _ = serve(control, 1, calls_body(call("getpid"), output_dir=str(out / "c2")))
    assert (
        again["ranks"][0]["returncode"] == os.getpid()
        and again["ranks"][0]["error"] is None
    )
    assert attach.parse_attach_request(calls_body(call("getpid")))["attaches"] is False
