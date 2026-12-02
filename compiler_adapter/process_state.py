"""Process state a candidate can leave behind that the boot state misses.

The boot state (:func:`forward._boot_state`) holds Python objects. A
candidate can also move state that lives in torch or in the process: the
precision and determinism flags, the default dtype, the current stream, the
storage of the model's parameters, ``sys.path`` and the environment. Putting
the boot state back returns none of it. :func:`fingerprint` reads it before
a candidate's file runs, and :func:`drift` names what the restore left
moved. Taken from sgl-project/sglang#53817 (``ProcessStateGuard`` and its
parameter-layout check).
"""

from __future__ import annotations

import hashlib
import os
import sys
import weakref

from . import compat
from .constants import ACTIVE_JOB_ENV


def _read(flags: dict, name: str, getter) -> None:
    try:
        flags[name] = getter()
    except Exception as error:  # a flag this torch build lacks reads alike
        flags[name] = f"unreadable: {type(error).__name__}"


def _flags(torch) -> dict:
    flags = {}
    _read(flags, "default_dtype", lambda: str(torch.get_default_dtype()))
    _read(
        flags, "float32_matmul_precision", lambda: torch.get_float32_matmul_precision()
    )
    _read(
        flags,
        "cuda.matmul.allow_tf32",
        lambda: bool(torch.backends.cuda.matmul.allow_tf32),
    )
    _read(
        flags,
        "cuda.matmul.allow_fp16_reduced_precision_reduction",
        lambda: bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
    )
    _read(
        flags,
        "cuda.matmul.allow_bf16_reduced_precision_reduction",
        lambda: bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
    )
    _read(flags, "cudnn.allow_tf32", lambda: bool(torch.backends.cudnn.allow_tf32))
    _read(
        flags, "cudnn.deterministic", lambda: bool(torch.backends.cudnn.deterministic)
    )
    _read(flags, "cudnn.benchmark", lambda: bool(torch.backends.cudnn.benchmark))
    _read(
        flags,
        "deterministic_algorithms",
        lambda: bool(torch.are_deterministic_algorithms_enabled()),
    )
    _read(flags, "grad_enabled", lambda: bool(torch.is_grad_enabled()))
    _read(flags, "inference_mode", lambda: bool(torch.is_inference_mode_enabled()))
    _read(
        flags,
        "current_stream",
        lambda: (
            int(torch.cuda.current_stream().cuda_stream)
            if torch.cuda.is_available()
            else None
        ),
    )
    return flags


def _layout(model) -> dict:
    """Each parameter's storage pointer, shape, stride and dtype by name."""
    named = getattr(model, "named_parameters", None)
    if not callable(named):
        return {}
    return {
        name: (
            parameter.data_ptr(),
            tuple(parameter.shape),
            tuple(parameter.stride()),
            str(parameter.dtype),
        )
        for name, parameter in named()
    }


def fingerprint(model) -> dict:
    """The state :func:`drift` compares; environment values only by digest."""
    return {
        "flags": _flags(compat.torch()),
        "layout": _layout(model),
        "path": list(sys.path),
        "env": {
            name: hashlib.sha256(value.encode()).hexdigest()
            for name, value in os.environ.items()
            if name != ACTIVE_JOB_ENV
        },
    }


def _layout_drift(before: dict, after: dict) -> list[str]:
    moved = sorted(
        name for name in set(before) | set(after) if before.get(name) != after.get(name)
    )
    if not moved:
        return []
    shown = ", ".join(moved[:5]) + (", ..." if len(moved) > 5 else "")
    return [f"parameter layout: {len(moved)} moved ({shown})"]


def drift(before: dict, after: dict) -> tuple[list[str], list[str]]:
    """What moved, as ``(fatal, kept)``.

    A torch flag or a parameter's layout that moved is fatal: the engine
    would compute differently from its boot. ``sys.path`` and environment
    variables are kept and named: the engine's runtime and the libraries it
    loads change them too while a candidate serves (an import path a module
    prepends; see :func:`forward._boot_state`). The adapter's own
    ``ACTIVE_JOB_ENV`` is left out.
    """
    fatal = [
        f"torch {name}: {before['flags'].get(name)!r} -> {after['flags'].get(name)!r}"
        for name in sorted(set(before["flags"]) | set(after["flags"]))
        if before["flags"].get(name) != after["flags"].get(name)
    ]
    fatal.extend(_layout_drift(before["layout"], after["layout"]))
    kept = ["sys.path"] if before["path"] != after["path"] else []
    kept.extend(
        f"os.environ.{name}"
        for name in sorted(set(before["env"]) | set(after["env"]))
        if before["env"].get(name) != after["env"].get(name)
    )
    return fatal, kept


# The fingerprint each swapped model was taken at, until its restore.
_REFERENCES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def take_reference(model, undo: list) -> dict:
    """Fingerprint ``model``'s process before a candidate's file runs.

    Kept for :func:`check_restored`; ``undo`` puts back the reference it
    replaced, so a load refused while a candidate is installed leaves that
    candidate's reference for its restore.
    """
    previous = _REFERENCES.get(model)
    taken = _REFERENCES[model] = fingerprint(model)

    def put_back():
        if previous is None:
            _REFERENCES.pop(model, None)
        else:
            _REFERENCES[model] = previous

    undo.append(put_back)
    return taken


def check_layout(model, reference: dict) -> None:
    """Raise when a parameter of ``model`` moved, was reshaped, restrided,
    retyped, added or removed since ``reference`` was taken."""
    moved = _layout_drift(reference["layout"], _layout(model))
    if moved:
        raise RuntimeError(f"process state drifted: {moved[0]}")


def check_restored(model, undo: list) -> tuple[dict, list[str]] | None:
    """Compare the restored process with the reference taken at load.

    Raises on fatal drift. Returns the reference (for the layout check
    after recapture) and what moved but was kept, or None when the swap
    took no reference (the banked boot swap). ``undo`` puts the reference
    back for a restore the rank group rolls back.
    """
    reference = _REFERENCES.pop(model, None)
    if reference is None:
        return None

    def reinstate():
        _REFERENCES[model] = reference

    undo.append(reinstate)
    fatal, kept = drift(reference, fingerprint(model))
    if fatal:
        raise RuntimeError("process state drifted: " + "; ".join(fatal))
    return reference, kept
