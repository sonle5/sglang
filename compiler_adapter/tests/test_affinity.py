"""Each scheduler rank on its own GPU's CPU socket (affinity.py), from a fake
sysfs, in every mode a boot installs the adapter in."""

import os
import sys
import types

import pytest

from compiler_adapter import affinity, compat, constants, plugin

# Local GPU id -> torch's PCI properties (domain, bus, device), or the error
# torch raises for it.
DEVICES = {
    0: (0x0000, 0x05, 0x00),  # node 1; its function 1 reads node 0
    1: (0x0000, 0x75, 0x01),  # node 0; device 00 on that bus reads node 1
    2: (0x0001, 0xF5, 0x00),  # node 1, in PCI domain 1
    3: (0x0000, 0x95, 0x00),  # numa_node reads -1
    4: (0x0000, 0xA5, 0x00),  # no sysfs entry
    5: AssertionError("Invalid device id"),
    6: AttributeError("no pci_bus_id on this build"),
    7: RuntimeError("HIP error: invalid device ordinal"),
}
NUMA_NODES = {
    "0000:05:00.0": "1",
    "0000:05:00.1": "0",
    "0000:75:01.0": "0",
    "0000:75:00.0": "1",
    "0001:f5:00.0": "1",
    "0000:95:00.0": "-1",
}
CPULISTS = {0: "0-23,96-119", 1: "24-47,120-139"}
NODE_CPUS = {
    0: set(range(0, 24)) | set(range(96, 120)),
    1: set(range(24, 48)) | set(range(120, 140)),
}
HOST = set(range(192))  # every CPU the container may run on

MODES = {
    "published launch": {},
    "engine control": {constants.OUTPUT_DIR_ENV: "control"},
    "banked forward alone": {constants.BANKED_ENV: "{}"},
    "the final: control and banked forward": {
        constants.OUTPUT_DIR_ENV: "control",
        constants.BANKED_ENV: "{}",
    },
}


def _properties(gpu_id):
    device = DEVICES[gpu_id]
    if isinstance(device, Exception):
        raise device
    domain, bus, slot = device
    return types.SimpleNamespace(
        pci_domain_id=domain, pci_bus_id=bus, pci_device_id=slot
    )


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A fake sysfs and CPU set; ``binds`` lists the nodes SGLang's
    ``numa_bind_to_node`` was asked for, ``bind`` is what it does."""
    for address, node in NUMA_NODES.items():
        (tmp_path / "pci" / address).mkdir(parents=True)
        (tmp_path / "pci" / address / "numa_node").write_text(node + "\n")
    for node, cpus in CPULISTS.items():
        (tmp_path / "node" / f"node{node}").mkdir(parents=True)
        (tmp_path / "node" / f"node{node}" / "cpulist").write_text(cpus + "\n")
    monkeypatch.setattr(affinity, "PCI_DEVICES", tmp_path / "pci")
    monkeypatch.setattr(affinity, "NODES", tmp_path / "node")
    state = types.SimpleNamespace(running=set(HOST), binds=[], slices=[])

    def sglang_bind(node):  # binds to the node's CPUs it may run on
        state.running = NODE_CPUS[node] & state.running

    state.bind = sglang_bind

    def numa_bind_to_node(node):
        state.binds.append(node)
        state.bind(node)

    monkeypatch.setattr(
        compat,
        "torch",
        lambda: types.SimpleNamespace(
            cuda=types.SimpleNamespace(get_device_properties=_properties)
        ),
    )
    monkeypatch.setattr(compat, "numa_bind_to_node", lambda: numa_bind_to_node)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(state.running), raising=False
    )
    return state


def _installed_hook(monkeypatch, tmp_path, env):
    """``plugin.install()`` under ``env``; its hook on the affinity call."""
    registered = {}
    registry = types.SimpleNamespace(
        register=lambda target, hook, kind: registered.__setitem__(target, (kind, hook))
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        types.SimpleNamespace(
            HookRegistry=registry,
            HookType=types.SimpleNamespace(
                AFTER="after", BEFORE="before", AROUND="around"
            ),
        ),
    )
    monkeypatch.delitem(sys.modules, "sglang.srt.server_args", raising=False)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    monkeypatch.setattr(plugin, "_installed", False)
    for name in (constants.OUTPUT_DIR_ENV, constants.BANKED_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(
            name, str(tmp_path / value) if name == constants.OUTPUT_DIR_ENV else value
        )
    plugin.install()
    kind, hook = registered[constants._SET_GPU_PROC_AFFINITY_TARGET]
    assert kind == "around"
    return hook


def _place(hook, state, gpu_id, running=HOST):
    """One rank's ``set_gpu_proc_affinity(gpu_id)`` through ``hook``."""
    state.running = set(running)
    hook(lambda gpu: state.slices.append(gpu), gpu_id)
    return state.running


@pytest.mark.parametrize("env", MODES.values(), ids=MODES)
def test_each_rank_binds_to_its_gpu_s_numa_node_in_every_mode(
    host, monkeypatch, tmp_path, capsys, env
):
    hook = _installed_hook(monkeypatch, tmp_path, env)
    capsys.readouterr()  # install()'s own lines

    assert [_place(hook, host, gpu) for gpu in (0, 1, 2)] == [
        NODE_CPUS[1],
        NODE_CPUS[0],
        NODE_CPUS[1],
    ]
    assert host.binds == [1, 0, 1]
    assert host.slices == []
    assert capsys.readouterr().err.splitlines() == [
        f"compiler adapter: pid {os.getpid()} gpu_id 0 runs on NUMA node 1 (44 CPUs)",
        f"compiler adapter: pid {os.getpid()} gpu_id 1 runs on NUMA node 0 (48 CPUs)",
        f"compiler adapter: pid {os.getpid()} gpu_id 2 runs on NUMA node 1 (44 CPUs)",
    ]


def test_a_rank_allowed_part_of_its_node_runs_on_that_part(
    host, monkeypatch, tmp_path, capsys
):
    # A container held to 8 of node 1's CPUs: the bind keeps those 8.
    hook = _installed_hook(monkeypatch, tmp_path, {})
    allowed = set(range(26, 34))

    assert _place(hook, host, 0, running=allowed) == allowed
    assert (host.binds, host.slices) == ([1], [])
    assert "runs on NUMA node 1 (8 CPUs)" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bind",
    [
        lambda state, node: None,  # no libnuma: SGLang warns and returns
        lambda state, node: setattr(state, "running", NODE_CPUS[node] | {0}),
    ],
    ids=["did nothing", "left a CPU of the other node"],
)
def test_a_bind_that_leaves_the_rank_off_its_node_keeps_sglang_s_slice(
    host, monkeypatch, tmp_path, capsys, bind
):
    hook = _installed_hook(monkeypatch, tmp_path, {})
    host.bind = lambda node: bind(host, node)

    _place(hook, host, 0)

    assert (host.binds, host.slices) == ([1], [0])
    assert capsys.readouterr().err.splitlines() == [
        "compiler adapter: gpu_id 0 is on NUMA node 1, but the bind left the "
        "rank off its CPUs; keeping SGLang's slice"
    ]


@pytest.mark.parametrize("gpu_id", [3, 4, 5, 6, 7])
def test_a_gpu_with_no_readable_node_keeps_sglang_s_slice(
    host, monkeypatch, tmp_path, capsys, gpu_id
):
    hook = _installed_hook(monkeypatch, tmp_path, {})

    assert _place(hook, host, gpu_id) == HOST
    assert (host.binds, host.slices) == ([], [gpu_id])
    assert capsys.readouterr().err.splitlines() == [
        f"compiler adapter: gpu_id {gpu_id} reads no NUMA node; keeping SGLang's slice"
    ]
