"""The forward swap, the boot state and the restore."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import marshal
import os
import sys
import types
import weakref
from pathlib import Path

from . import compat
from .constants import (
    BANKED_ACTIVATION,
    BANKED_ENV,
    BASELINE_FORWARD_ATTR,
    OUTPUT_DIR_ENV,
)
from .errors import Refused
from .graphs import _innermost
from .records import _write_record


class _ClassDefinedForwardBaseline(functools.partial):
    """A saved class-defined forward, callable without an instance override."""


def _control_root(control_root=None) -> Path:
    if control_root is not None:
        root = Path(control_root)
        if not root.is_dir():
            raise Refused(f"engine-control directory is missing: {root}")
        return root
    raw = os.environ.get(OUTPUT_DIR_ENV)
    if not raw:
        raise Refused(f"{OUTPUT_DIR_ENV} is not set")
    root = Path(raw)
    if not root.is_dir():
        raise Refused(f"{OUTPUT_DIR_ENV} is not a directory: {root}")
    return root


def _source_path(raw: str, control_root) -> Path:
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise Refused(f"staged source must be relative under {OUTPUT_DIR_ENV}: {raw}")
    root = _control_root(control_root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise Refused(f"staged source escapes {OUTPUT_DIR_ENV}: {raw}")
    return path


def _forward_model(scheduler, *, required: bool = True):
    runner = getattr(scheduler.tp_worker, "model_runner", None)
    model = getattr(runner, "model", None)
    if required and model is None:
        raise Refused("the target model runner exposes no model forward")
    return model


def _class_forward(model):
    """The forward the loaded model's class defines, refused if not served."""
    function = inspect.getattr_static(type(model), "forward", None)
    baseline = vars(model).get(BASELINE_FORWARD_ATTR)
    installed = BASELINE_FORWARD_ATTR in vars(model) and isinstance(
        baseline, _ClassDefinedForwardBaseline
    )
    reason = (
        "the model has an instance forward override, so its served "
        "forward is not its class's; restore it first"
        if "forward" in vars(model) and not installed
        else f"{type(model).__qualname__}.forward is not a Python function: "
        f"{type(function).__name__}"
        if not isinstance(function, types.FunctionType)
        else None
    )
    if reason is not None:
        raise Refused(f"no stock forward: {reason}")  # gate: containment:407
    return function


def stock_forward_digest(model) -> str:
    """sha256 of the model class's qualified name and its forward's code.

    The code is the innermost function under any decorator, so two ranks
    agree only when they loaded the same class with the same forward.
    """
    cls = type(model)
    code = _innermost(_class_forward(model)).__code__
    return hashlib.sha256(
        f"{cls.__module__}.{cls.__qualname__}\0".encode() + marshal.dumps(code)
    ).hexdigest()


def _stock_forward(model) -> dict:
    """The class forward as a candidate: same code, its own function object.

    Delivery shims replace a counted function's ``__code__``, so the
    candidate is a copy sharing the class function's code, globals and
    closure; the class's own function is never shimmed or rebound, and a
    restore leaves the boot forward exactly as it was. The copy drops
    ``__wrapped__``, so the shim counts the decorated forward itself.
    """
    function = _class_forward(model)
    candidate = types.FunctionType(
        function.__code__,
        function.__globals__,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    candidate.__kwdefaults__ = function.__kwdefaults__
    candidate.__dict__.update(
        {key: value for key, value in vars(function).items() if key != "__wrapped__"}
    )
    candidate.__qualname__ = function.__qualname__
    candidate.__module__ = function.__module__
    candidate.__doc__ = function.__doc__
    cls = type(model)
    return {
        "path": f"stock:{cls.__module__}.{cls.__qualname__}.forward",
        "sha256": stock_forward_digest(model),
        "candidate": candidate,
    }


def _prepare_forward(
    control_root,
    forward: str,
    forward_sha256: str,
) -> dict:
    """Read and identify one staged forward file without executing it."""
    path = _source_path(forward, control_root)
    if not path.is_file():
        raise Refused(f"staged forward is missing: {path}")
    source = path.read_bytes()
    found = hashlib.sha256(source).hexdigest()
    if found != forward_sha256:
        raise Refused(f"forward source is {found}, not {forward_sha256}")
    return {
        "path": forward,
        "origin": str(path),
        "sha256": found,
        "source": source,
    }


def _exec_forward(
    prepared: dict, *, job: str, attempt: str, rank: int, namespace: dict | None = None
):
    """Execute one candidate in the fresh namespace of this rank; returns
    its ``forward`` and its optional ``teardown`` (None when it defines
    none), which undoes what the restore's walk does not reach
    (nexus-compiler#722). ``namespace``, an empty dict when given, is the
    one the file runs in, so a caller still reads what a file that failed
    after it ran had defined (#49 review round 2)."""
    namespace = {} if namespace is None else namespace
    namespace.update(
        {
            "__name__": f"_compiler_forward_{job}_{attempt}_{rank}",
            "__file__": prepared["path"],
            "__package__": None,
            "__cached__": None,
        }
    )
    try:
        exec(
            compile(
                prepared["source"],
                prepared["origin"],
                "exec",
                dont_inherit=True,
            ),
            namespace,
        )
    except BaseException as error:
        raise RuntimeError(
            f"forward exec failed: {type(error).__name__}: {error}"
        ) from error
    candidate = namespace.get("forward")
    if not isinstance(candidate, types.FunctionType):
        raise RuntimeError("forward file must define a forward function")
    teardown = namespace.get("teardown")
    if teardown is not None and not callable(teardown):
        raise RuntimeError("a forward file's teardown must be callable")
    return candidate, teardown


_BOOT_STATES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


# Each served candidate's teardown(), until its restore runs it.
_TEARDOWNS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _entries(kind: str, target) -> dict:
    """``target``'s entries by key, copied without calling its overrides."""
    if kind in ("class", "reached"):
        return dict(target.__dict__)
    if kind == "list":
        return dict(enumerate(list.copy(target)))
    if kind == "set":
        return dict.fromkeys(set.copy(target), True)
    return dict(dict.items(target))


def _label(path, member: bool = False) -> str:
    """``a.b.c`` for the path ``(("a", "b"), "c")``; a set ``member`` is
    shown by its repr. The walk keeps keys as they are and names only what
    differs, since an engine object's ``__str__`` can fail or be slow (a
    tensor key)."""
    if not isinstance(path, tuple):
        return path
    parent, key = path
    try:
        shown = str(key) if type(key) in (str, int) and not member else repr(key)[:80]
    except Exception:
        shown = f"<unnamed {type(key).__name__}>"
    return f"{_label(parent)}.{shown}"


def _is_code(value) -> bool:
    """A function, method or method descriptor: what a candidate patches
    into a class, unlike the counters, flags and singletons the engine's
    runtime sets on it."""
    return inspect.isroutine(value) or isinstance(
        value, (classmethod, staticmethod, property)
    )


def _boot_state(model) -> list:
    """Copies of what a candidate can rebind besides ``forward``.

    Fig. 3 tears a candidate down with restore, unload modules and
    recapture (l.473-479). The candidate's file runs in a namespace that is
    then dropped, but what it set elsewhere outlives it: attributes and
    hooks on the model's submodules, what it changed inside a dict, list or
    set they hold at any depth (#247 b), the classes of what they hold (a
    submodule's, a backend object's; #247 c), values it rebound or added in
    imported modules (a wrapped function, a pre-filled config table, a
    module object), and modules it imported first or replaced in
    ``sys.modules``. :func:`_return_to` puts those back, as Fig. 3 unloads
    modules. Modules are copied one level deep: what is inside a value a
    module holds is the engine's runtime state too (a hook-id counter, an
    import path it prepended), which a restore must not undo, so a change
    there is left to the stock-null measurement (#247). Classes reached
    through a plain object the model holds (kind ``reached``) are compared
    for code only: their data attributes are the engine's runtime state
    too (``RemovableHandle.next_id`` for a hook handle a layer holds;
    #259 re-review N-F1).
    compiler_adapter's own modules and classes are left alone, and so are the
    attributes of plain objects other than classes. Each entry is
    ``(path, kind, target, items, skip)``.
    """
    named = (
        model.named_modules()
        if callable(getattr(model, "named_modules", None))
        else [("", model)]
    )
    state, seen, classes = [], set(), {}
    own = __name__.partition(".")[0]

    def hold(path, top, skip=frozenset()):
        pending = [(path, top)]
        while pending:
            path, value = pending.pop()
            # type(), not isinstance: an object's __class__ can be a
            # property that warns or fails.
            kind = next(
                (
                    name
                    for name, base in (
                        ("dict", dict),
                        ("list", list),
                        ("set", set),
                        ("tuple", (tuple, frozenset)),
                    )
                    if issubclass(type(value), base)
                ),
                None,
            )
            if kind is None:
                for cls in type(value).__mro__:
                    if (
                        cls is not object
                        and id(cls) not in classes
                        and str(cls.__module__).partition(".")[0] != own
                    ):
                        classes[id(cls)] = cls
            elif id(value) not in seen:
                seen.add(id(value))
                items = (
                    dict(enumerate(value)) if kind == "tuple" else _entries(kind, value)
                )
                if kind != "tuple":
                    state.append(
                        (
                            path,
                            kind,
                            value,
                            items,
                            skip if value is top else frozenset(),
                        )
                    )
                pending.extend(
                    ((path, key), item) for key, item in items.items() if kind != "set"
                )
                pending.extend((path, item) for item in items if kind == "set")

    exact = set()
    for name, submodule in named:
        hold(
            f"model.{name}" if name else "model",
            vars(submodule),
            frozenset({"forward", BASELINE_FORWARD_ATTR})
            if submodule is model
            else frozenset(),
        )
        hold("", submodule)
        exact.update(id(cls) for cls in type(submodule).__mro__)
    for cls in classes.values():
        state.append(
            (
                f"{cls.__module__}.{cls.__qualname__}",
                "class" if id(cls) in exact else "reached",
                cls,
                _entries("class", cls),
                frozenset(),
            )
        )
    for name, module in list(sys.modules.items()):
        namespace = getattr(module, "__dict__", None)
        if (
            isinstance(module, types.ModuleType)
            and isinstance(namespace, dict)
            and name.partition(".")[0] != own
        ):
            state.append((name, "module", namespace, dict(namespace), frozenset()))
    state.append(("sys.modules", "module", sys.modules, dict(sys.modules), frozenset()))
    return state


def _return_to(state: list, kept: list | None = None) -> list[str]:
    """Put back every value ``state`` holds that differs now; name each.

    What the model reaches is put back exactly: a name or member added
    since is deleted, and a list is put back whole. A name added to a
    module or to ``sys.modules`` is left and named in ``kept``: the
    engine's own runtime adds those while a candidate serves, and deleting
    them breaks it (a ``torch.compile`` recompile's ``__compiled_fn_*``
    global; a module registering a torch library, which cannot be imported
    twice; #246 re-review N3). So is a data attribute of a class reached
    through a plain held object that was set or changed since; a function
    or descriptor there is put back (#259 re-review N-F1). A module the
    candidate imported first stays loaded (#247)."""
    own = __name__.partition(".")[0]
    changed = []
    for path, kind, target, items, skip in state:
        current = _entries(kind, target)
        keys = [*items, *(key for key in current if key not in items)]
        if target is sys.modules:
            keys = [key for key in keys if str(key).partition(".")[0] != own]
        differs = False
        for key in keys:
            if key in skip:
                continue
            had = key in items
            if had and key in current and current[key] is items[key]:
                continue
            if not had and key not in current:
                continue
            if not had and kind == "module":
                if kept is not None:
                    kept.append(_label((path, key)))
                continue
            if kind == "reached" and not any(
                _is_code(side[key]) for side in (items, current) if key in side
            ):
                if kept is not None:
                    kept.append(_label((path, key)))
                continue
            differs = True
            if kind in ("class", "reached"):
                if had:
                    setattr(target, key, items[key])
                else:
                    delattr(target, key)
            elif kind == "set":
                if had:
                    target.add(key)
                else:
                    target.discard(key)
            elif kind in ("dict", "module"):
                if had:
                    target[key] = items[key]
                else:
                    del target[key]
            changed.append(_label((path, key), kind == "set"))
        if kind == "list" and differs:
            target[:] = [items[index] for index in range(len(items))]
    return changed


def _swap_forward(
    model,
    candidate,
    undo: list,
    boot: list | None = None,
    teardown=None,
) -> None:
    """Install ``candidate`` and remember the baseline's instance value.

    ``boot`` is the :func:`_boot_state` taken before the candidate's file
    ran; :func:`_restore_forward` returns the engine to it. ``teardown``
    is the file's own (:func:`_exec_forward`), kept for its restore
    (:func:`_take_teardown`).
    """
    if BASELINE_FORWARD_ATTR in vars(model):
        raise Refused("a forward candidate is already installed; restore it first")
    baseline = model.forward
    if "forward" not in vars(model):
        baseline = _ClassDefinedForwardBaseline(baseline)
    setattr(model, BASELINE_FORWARD_ATTR, baseline)
    try:
        model.forward = types.MethodType(candidate, model)
    except BaseException:
        delattr(model, BASELINE_FORWARD_ATTR)
        raise
    if boot is not None:
        _BOOT_STATES[model] = boot
    if teardown is not None:
        _TEARDOWNS[model] = teardown

    def restore():
        _BOOT_STATES.pop(model, None)
        _TEARDOWNS.pop(model, None)
        if isinstance(baseline, _ClassDefinedForwardBaseline):
            vars(model).pop("forward", None)
            restored = "forward" not in vars(model)
        else:
            model.forward = baseline
            restored = model.forward is baseline
        if not restored:
            raise RuntimeError("forward baseline identity was not restored")
        delattr(model, BASELINE_FORWARD_ATTR)

    undo.append(restore)


def _around_init_all_cuda_graphs(original, scheduler, *args, **kwargs):
    """Install the banked forward (``BANKED_ENV``) before the boot capture,
    and record on each rank whether the capture called it.

    The file is checked against its sha256 and executed like a job's
    candidate. A capture that never called it is recorded inactive and
    logs nothing; ``banked_candidate.proof`` then refuses the boot.
    """
    dist = compat.torch_distributed()

    spec = json.loads(os.environ[BANKED_ENV])
    rank = dist.get_rank() if dist.is_initialized() else 0
    source = Path(spec["path"]).read_bytes()
    found = hashlib.sha256(source).hexdigest()
    if found != spec["sha256"]:
        raise RuntimeError(
            f"banked forward {spec['path']} is {found}, not {spec['sha256']}"
        )
    candidate, teardown = _exec_forward(
        {"path": spec["path"], "origin": spec["path"], "source": source},
        job="banked",
        attempt="boot",
        rank=rank,
    )
    calls = []

    def counted(model, *a, **k):
        calls.append(1)
        return candidate(model, *a, **k)

    # A restore of this boot runs the file's teardown() first, as any
    # restore does (nexus-compiler#722, #49 review F1).
    _swap_forward(_forward_model(scheduler), counted, [], teardown=teardown)
    result = original(scheduler, *args, **kwargs)
    active = bool(calls)
    _write_record(
        Path(spec["record_dir"]) / f"rank-{rank}.json",
        {"sha256": found, "rank": rank, "active": active, "capture_calls": len(calls)},
    )
    if active:
        print(BANKED_ACTIVATION.format(sha256=found), file=sys.stderr, flush=True)
    return result


def _restore_forward(model, undo: list) -> tuple[list[str], list[str]] | None:
    """Put back the saved instance value and the boot state, then expose a
    rollback. Returns what the candidate had changed outside ``forward``
    and the module names added since that were kept (see
    :func:`_return_to`), or None when the swap kept no boot state (the
    banked boot swap)."""
    baseline = getattr(model, BASELINE_FORWARD_ATTR)
    active = model.forward
    boot = _BOOT_STATES.pop(model, None)
    reached = None if boot is None else _boot_state(model)
    if isinstance(baseline, _ClassDefinedForwardBaseline):
        vars(model).pop("forward", None)
        restored = "forward" not in vars(model)
    else:
        model.forward = baseline
        restored = model.forward is baseline
    if not restored:
        raise RuntimeError("forward baseline identity was not restored")
    delattr(model, BASELINE_FORWARD_ATTR)

    def reinstate():
        setattr(model, BASELINE_FORWARD_ATTR, baseline)
        model.forward = active
        if model.forward is not active:
            raise RuntimeError("forward candidate identity was not restored")
        if boot is not None:
            _return_to(reached)
            _BOOT_STATES[model] = boot

    undo.append(reinstate)
    if boot is None:
        return None
    kept = []
    changed = _return_to(boot, kept)
    left = _return_to(boot)
    if left:
        raise RuntimeError(f"boot state was not restored: {left}")
    return changed, kept


def _take_teardown(model):
    """The served candidate's teardown, taken for its restore to run: it
    runs once, so a restore that fails after it does not keep it."""
    return _TEARDOWNS.pop(model, None)


def _forward_swap_active(scheduler) -> bool:
    model = _forward_model(scheduler, required=False)
    return model is not None and BASELINE_FORWARD_ATTR in vars(model)


def _forward_installed(scheduler) -> bool:
    model = _forward_model(scheduler, required=False)
    if model is None or BASELINE_FORWARD_ATTR not in vars(model):
        return False
    baseline = getattr(model, BASELINE_FORWARD_ATTR)
    return model.forward is not baseline
