"""Recorded text for decode readings.

The contract: ``replay_text[i]`` is output token i of the request. Output
token 0 comes from prefill and stays the model's own, so ``replay_text[0]``
is never committed and the first decode step commits ``replay_text[1]``.

A request gives its text in ``sampling_params.custom_params`` under
``REPLAY_TEXT_KEY`` as a list of token ids. Each decode step commits the
text's next token in the drafts the target verifies and in the bonus token,
leaving acceptance and every operation of the step alone. A row without a
text, or past its text's end, keeps the model's own tokens.

The control route declares the key as ``REPLAYS_TEXT`` beside
``swap_replaces`` only when every rank writes a capability record with the
same key. DSpark is the speculative worker with the ``propose`` and
``accept_and_finalize`` hook points; the key is installed and declared only
when the worker forces acceptance (``_simulate_acc_len > 0``), because at
natural acceptance the forced drafts in ``verify_ids`` would make the
accepted length the text's, not the draft model's. An engine without the
hook points or forced acceptance declares nothing.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from . import compat
from .constants import REPLAYS_TEXT, REPLAY_TEXT_KEY
from .records import _write_record

_CAPABILITY_DIR = "replays-text"
_INSTALLED_ATTR = "_compiler_replay_text_installed"
_KEY_ATTR = "_compiler_replay_text_key"


def capability_path(output_dir: Path, rank: int) -> Path:
    return Path(output_dir) / "control" / _CAPABILITY_DIR / f"rank-{rank}.json"


def write_capability(output_dir: Path, rank: int, key: str | None) -> None:
    _write_record(
        capability_path(output_dir, rank),
        {
            "rank": rank,
            "pid": os.getpid(),
            REPLAYS_TEXT: key,
        },
    )


def declared_replay_key(output_dir: Path, ranks: int) -> str | None:
    """The key every rank declared, or None if any rank did not."""
    keys = []
    for rank in range(ranks):
        try:
            record = json.loads(capability_path(output_dir, rank).read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict):
            return None
        recorded_rank = record.get("rank")
        if isinstance(recorded_rank, bool) or recorded_rank != rank:
            return None
        key = record.get(REPLAYS_TEXT)
        if not isinstance(key, str) or not key:
            return None
        keys.append(key)
    return keys[0] if keys and len(set(keys)) == 1 else None


def _text(req) -> list | None:
    params = getattr(req, "sampling_params", None)
    custom = getattr(params, "custom_params", None)
    if not isinstance(custom, Mapping):
        return None
    value = custom.get(REPLAY_TEXT_KEY)
    if not isinstance(value, (list, tuple)):
        return None
    if not all(isinstance(token, int) and not isinstance(token, bool) for token in value):
        return None
    return value


def _prompt_len(req) -> int | None:
    for name in ("origin_input_ids", "origin_input_ids_unpadded"):
        ids = getattr(req, name, None)
        if ids is not None:
            return len(ids)
    return None


def _forced_acceptance(worker) -> bool:
    value = getattr(worker, "_simulate_acc_len", None)
    if value is None or isinstance(value, bool):
        return False
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return False


def install(scheduler) -> str | None:
    """Wrap DSpark's draft proposal and accept hook points when present."""
    worker = getattr(scheduler, "draft_worker", None)
    if worker is None:
        return None
    if getattr(worker, _INSTALLED_ATTR, False):
        key = getattr(worker, _KEY_ATTR, None)
        return key if isinstance(key, str) and key else None
    if not _forced_acceptance(worker):
        return None
    proposer = getattr(worker, "_proposer", None)
    executor = getattr(worker, "_verify_executor", None)
    propose = getattr(proposer, "propose", None)
    finalize = getattr(executor, "accept_and_finalize", None)
    if not (callable(propose) and callable(finalize)):
        return None

    state = {
        "key": None,
        "rows": {},
        "some": False,
        "table": None,
        "prompts": None,
        "ahead": None,
        "pending": None,
    }

    def proposing(*args, **kwargs):
        state["pending"] = None
        # Resolve on the class so a candidate that rebinds either hook point
        # after install still runs inside the wrapper.
        method = getattr(type(proposer), "propose", None)
        made = (
            method(proposer, *args, **kwargs)
            if callable(method)
            else propose(*args, **kwargs)
        )
        draft_block = getattr(made, "draft_block", None)
        drafts = getattr(draft_block, "draft_tokens", None)
        if drafts is None or getattr(drafts, "ndim", 0) != 2:
            return made
        batch = kwargs.get("batch")
        if batch is None and args:
            batch = args[0]
        if batch is None:
            return made
        reqs = getattr(batch, "reqs", None)
        if reqs is None:
            return made
        bs = drafts.shape[0]
        if bs <= 0 or len(reqs) < bs:
            return made
        torch = compat.torch()
        device = drafts.device
        width = drafts.shape[1]
        live_reqs = list(reqs)[:bs]
        key = (device, width, tuple(map(id, live_reqs)))
        if key != state["key"]:
            cache = state["rows"]
            cached = {}
            rows = []
            prompts = []
            for req in live_reqs:
                rid = id(req)
                entry = cache.get(rid)
                if entry is None or entry[0] is not req:
                    prompt = _prompt_len(req)
                    text = _text(req) if prompt is not None else None
                    if text is not None:
                        ids = list(text)
                        row = torch.tensor([-1, *ids[1:], -1], dtype=torch.int64)
                    else:
                        row = torch.tensor([-1, -1], dtype=torch.int64)
                    entry = (req, row, prompt)
                cached[rid] = entry
                rows.append(entry[1])
                prompts.append(entry[2] - 1 if entry[2] is not None else 0)
            some = any(row.shape[0] > 2 for row in rows)
            state["key"] = key
            state["rows"] = cached
            state["some"] = some
            if some:
                state["table"] = torch.nn.utils.rnn.pad_sequence(
                    rows, batch_first=True, padding_value=-1
                ).to(device)
                state["prompts"] = torch.tensor(
                    prompts, dtype=torch.int64, device=device
                )
                state["ahead"] = torch.arange(
                    width, dtype=torch.int64, device=device
                )
            else:
                state["table"] = None
                state["prompts"] = None
                state["ahead"] = None
        if not state["some"]:
            return made
        prefix_lens = getattr(batch, "seq_lens", None)
        if prefix_lens is None:
            return made
        if hasattr(prefix_lens, "to"):
            if prefix_lens.numel() < bs:
                return made
            if prefix_lens.dtype != torch.int64 or prefix_lens.device != device:
                prefix_lens = prefix_lens.to(device=device, dtype=torch.int64)
            next_pos = prefix_lens[:bs] - state["prompts"]
        else:
            values = list(prefix_lens)[:bs]
            if len(values) < bs:
                return made
            next_pos = (
                torch.tensor(values, dtype=torch.int64, device=device)
                - state["prompts"]
            )
        table = state["table"]
        places = (next_pos[:, None] + state["ahead"]).clamp_(0, table.shape[1] - 1)
        text = table.gather(1, places)
        torch.where(text < 0, drafts, text, out=drafts)
        verify_ids = getattr(made, "verify_ids", None)
        if (
            verify_ids is not None
            and getattr(verify_ids, "ndim", 0) == 2
            and verify_ids.shape[0] >= bs
        ):
            fold_cols = min(width, verify_ids.shape[1] - 1)
            if fold_cols > 0:
                verify_ids[:bs, 1 : 1 + fold_cols].copy_(drafts[:, :fold_cols])
        state["pending"] = {
            "bs": bs,
            "table": table,
            "next_pos": next_pos,
            "rows": getattr(batch, "req_pool_indices", None),
        }
        return made

    def finalizing(*args, **kwargs):
        method = getattr(type(executor), "accept_and_finalize", None)
        accept = (
            method(executor, *args, **kwargs)
            if callable(method)
            else finalize(*args, **kwargs)
        )
        pending = state["pending"]
        state["pending"] = None
        if pending is None or accept is None:
            return accept
        torch = compat.torch()
        bs = pending["bs"]
        table = pending["table"]
        next_pos = pending["next_pos"]
        kept_raw = getattr(accept, "num_correct_drafts", None)
        bonus = getattr(accept, "bonus_tokens", None)
        if kept_raw is None or bonus is None:
            return accept
        if hasattr(kept_raw, "reshape"):
            kept = kept_raw.reshape(-1)[:bs]
            if kept.numel() < bs:
                return accept
            kept = kept.to(dtype=torch.int64)
        else:
            values = list(kept_raw)[:bs]
            if len(values) < bs:
                return accept
            kept = torch.tensor(values, dtype=torch.int64, device=table.device)
        bonus_view = bonus.reshape(-1)
        if bonus_view.numel() < bs:
            return accept
        at = kept.reshape(bs, 1)
        places = (next_pos[:, None] + at).clamp_(0, table.shape[1] - 1)
        text = table.gather(1, places)
        bonus_cols = bonus_view[:bs].reshape(bs, 1)
        torch.where(text < 0, bonus_cols, text, out=bonus_cols)
        tokens = getattr(accept, "tokens", None)
        if (
            tokens is not None
            and getattr(tokens, "ndim", 0) == 2
            and tokens.shape[0] >= bs
            and tokens.shape[1] > 0
        ):
            tokens[:bs].view(bs, -1).scatter_(1, at, bonus_cols.to(tokens.dtype))
        relay = getattr(
            getattr(executor, "verify_epilogue", None),
            "future_relay",
            None,
        )
        output_tokens = getattr(relay, "output_tokens", None)
        if output_tokens is not None:
            rows = pending.get("rows")
            if rows is None:
                rows = torch.arange(
                    bs, dtype=torch.int64, device=output_tokens.device
                )
            elif hasattr(rows, "numel"):
                rows = rows[:bs].to(device=output_tokens.device, dtype=torch.int64)
            else:
                rows = torch.tensor(
                    list(rows)[:bs], dtype=torch.int64, device=output_tokens.device
                )
            if rows.numel() >= bs:
                output_tokens[rows] = bonus_view[:bs].to(
                    device=output_tokens.device, dtype=output_tokens.dtype
                )
        return accept

    proposer.propose = proposing
    executor.accept_and_finalize = finalizing
    setattr(worker, _INSTALLED_ATTR, True)
    setattr(worker, _KEY_ATTR, REPLAY_TEXT_KEY)
    return REPLAY_TEXT_KEY
