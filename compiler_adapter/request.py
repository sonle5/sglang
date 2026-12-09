"""Parsing of a hot-reload request."""

from __future__ import annotations

from pathlib import Path

from .constants import _NAME, _SHA256, RECAPTURE_ROLES


def parse_request(
    body,
) -> tuple[str, str | None, str | None, bool, tuple[str, ...] | None]:
    """``(job, forward, forward_sha256, restore, recapture_roles)``.

    The stock forward is read by :func:`parse_stock_forward`.
    """
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    job = body.get("job")
    if not isinstance(job, str) or not _NAME.match(job):
        raise ValueError(
            f"job {job!r} must be a plain name: letters, digits, '.', '_' "
            "or '-', not starting with a separator"
        )
    stock_forward = parse_stock_forward(body)
    restore = body.get("restore") is True
    forward = body.get("forward")
    forward_sha256 = body.get("forward_sha256")
    unknown = sorted(
        set(body)
        - {
            "job",
            "forward",
            "forward_sha256",
            "stock_forward",
            "restore",
            "recapture_roles",
        }
    )
    if unknown:
        raise ValueError(
            "the route takes a forward, the stock forward or a restore; "
            "unknown keys: " + ", ".join(unknown)
        )
    if forward is not None and (
        not isinstance(forward, str)
        or not forward
        or Path(forward).is_absolute()
        or ".." in Path(forward).parts
    ):
        raise ValueError(
            "forward must be a relative path under NEXUS_COMPILER_ENGINE_CONTROL_DIR"
        )
    if forward is None:
        if forward_sha256 is not None:
            raise ValueError("forward_sha256 requires forward")
    elif not isinstance(forward_sha256, str) or not _SHA256.fullmatch(forward_sha256):
        raise ValueError("forward_sha256 must be a sha256 hex digest")
    recapture_roles = body.get("recapture_roles")
    if recapture_roles is not None:
        if (
            not isinstance(recapture_roles, list)
            or not recapture_roles
            or not all(isinstance(role, str) for role in recapture_roles)
        ):
            raise ValueError(
                "recapture_roles must be a non-empty list of graph role names"
            )
        if len(set(recapture_roles)) != len(recapture_roles):
            raise ValueError("recapture_roles must not contain duplicates")
        unknown = sorted(set(recapture_roles) - set(RECAPTURE_ROLES))
        if unknown:
            raise ValueError("unknown recapture_roles: " + ", ".join(unknown))
        recapture_roles = tuple(
            role for role in RECAPTURE_ROLES if role in recapture_roles
        )
    if restore and forward is not None:
        raise ValueError("restore takes no forward or forward_sha256")
    if not (restore or stock_forward or forward is not None):
        raise ValueError("a request names a forward, the stock forward or a restore")
    return job, forward, forward_sha256, restore, recapture_roles


def parse_stock_forward(body) -> bool:
    """Whether ``body`` asks for the stock forward, which names nothing else.

    The stock forward is resolved on each rank from the loaded model class,
    so a request naming a file or a restore beside it
    would name two candidates.
    """
    value = body.get("stock_forward", False) if isinstance(body, dict) else (False)
    if not isinstance(value, bool):
        raise ValueError("stock_forward must be true or false")
    if value:
        named = sorted(
            key
            for key in ("forward", "forward_sha256", "restore")
            if body.get(key) not in (None, False)
        )
        if named:
            raise ValueError(
                "stock_forward takes no "
                + ", ".join(named)
                + "; the stock forward is the loaded model class's"
            )
    return value
