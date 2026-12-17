# compiler_adapter

This fork's additions for nexus-compiler, kept in this one directory so a
sync from upstream SGLang touches nothing of ours. The only file outside it
is `.github/ISSUE_TEMPLATE/agentic-compiler.yml`: GitHub reads issue forms
from that directory only.

It holds two things:

- **The adapter** (the Python package): hot reload of the forward, graph
  recapture, restore, step records, each rank's CPU socket, attention-DP
  groups pausing at the same step (`pause_vote.py`, sonle5/sglang#29) and a
  bounded profiler attach to each rank's own process (once per process),
  loaded by SGLang through the `sglang.srt.plugins` entry points.
  nexus-compiler reaches it only through the contract in its
  `nexus_compiler/engines/ADAPTER.md`; it has no say in how a session runs.
- **The setup-image recipe** (`Containerfile`, `rust_image/`): packaging, not
  adapting. It turns this repository at a commit into a bootable image, as
  `docker/rocm.Dockerfile` does for upstream (where aiter is pinned and
  built). It starts from the published image and replaces only `python/`,
  `rust/`, `test/`, the Rust extensions and any dependency the recipe pins
  explicitly (none now); aiter, torch, triton, other dependencies and the
  AOT kernels come from that base unchanged. It also gives the base's
  runtime ROCm tree the two library names rocprofiler-register opens for an
  attached profiler, the attach tool with its library's name, and a fixed
  path, `/opt/rocm-sdk-core`, so the attach loads no second ROCm tree.

## Changing the recipe

The nexus-compiler builder builds a commit with that commit's own
`compiler_adapter/Containerfile`, so an engine change that needs a different
image (a new aiter commit, a dependency, a crate) edits the recipe in the
same commit. Its path is fixed by the builder's `build.sh`: edit the file in
place, do not move or rename it.

A recipe change has a cost: GPUs booked for the session wait idle through
the build, and every new image pays a cold boot. Rebuilding something the
base provides (aiter, say) takes far longer than the delta build.

`tests/test_rust_image.py` checks on CPU that the recipe builds every
Rust extension `rust/` declares; the build itself checks the rest.
