"""Each scheduler rank on its own GPU's CPU socket (nexus-compiler#635).

SGLang's ROCm image sets ``SGLANG_SET_CPU_AFFINITY=1``, under which
``set_gpu_proc_affinity`` gives local rank i the i-th slice of all host
cores, whatever socket its GPU sits on. Around that call, a rank binds to
its GPU's NUMA node with SGLang's own ``numa_bind_to_node`` instead. The node
is read from sysfs at the PCI address torch reports for the device. A GPU
that reads no node, or a bind that leaves the rank on CPUs outside its node,
keeps SGLang's slice.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import compat

#: Where the kernel lists PCI devices and NUMA nodes; tests point these at a
#: fake sysfs.
PCI_DEVICES = Path("/sys/bus/pci/devices")
NODES = Path("/sys/devices/system/node")


def gpu_numa_node(gpu_id: int) -> int | None:
    """The NUMA node of local GPU ``gpu_id``: sysfs's ``numa_node`` at the
    PCI address torch reports for it, function 0. ``None`` when torch cannot
    describe the device or sysfs gives no node (-1, or no entry)."""
    try:
        device = compat.torch().cuda.get_device_properties(gpu_id)
        address = (
            f"{device.pci_domain_id:04x}:{device.pci_bus_id:02x}:"
            f"{device.pci_device_id:02x}.0"
        )
        node = int((PCI_DEVICES / address / "numa_node").read_text())
    except (AssertionError, AttributeError, RuntimeError, OSError, ValueError):
        return None
    return node if node >= 0 else None


def node_cpus(node: int) -> set[int]:
    """The CPUs sysfs lists for NUMA node ``node``; none if it lists none."""
    try:
        listed = (NODES / f"node{node}" / "cpulist").read_text().split(",")
    except OSError:
        return set()
    cpus = set()
    for span in filter(None, (item.strip() for item in listed)):
        first, _, last = span.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def around_set_gpu_proc_affinity(original, gpu_id, *args, **kwargs):
    """``set_gpu_proc_affinity``'s AROUND hook: the rank runs on its GPU's
    node's CPUs, or SGLang's slice applies as before."""
    node = gpu_numa_node(gpu_id)
    if node is None:
        why = "reads no NUMA node"
    else:
        compat.numa_bind_to_node()(node)
        running = os.sched_getaffinity(0)
        if running and running <= node_cpus(node):
            print(
                f"compiler adapter: pid {os.getpid()} gpu_id {gpu_id} runs on "
                f"NUMA node {node} ({len(running)} CPUs)",
                file=sys.stderr,
                flush=True,
            )
            return None
        why = f"is on NUMA node {node}, but the bind left the rank off its CPUs"
    print(
        f"compiler adapter: gpu_id {gpu_id} {why}; keeping SGLang's slice",
        file=sys.stderr,
        flush=True,
    )
    return original(gpu_id, *args, **kwargs)
