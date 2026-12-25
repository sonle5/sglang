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
``accept_and_finalize`` hook points; an engine without them declares
nothing.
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


def _batch_table(torch, reqs, device, cache):
    texts = [_text(req) for req in reqs]
    prompts = [_prompt_len(req) for req in reqs]
    active = any(
        text is not None and prompt is not None and len(text) > 1
        for text, prompt in zip(texts, prompts)
    )
    if not active:
        return None
    key = (
        str(torch.device(device)),
        tuple(
            None if text is None or prompt is None else (id(text), len(text), prompt)
            for text, prompt in zip(texts, prompts)
        ),
    )
    if cache[0] == key:
        return cache[1]
    width = max((len(text) for text in texts if text is not None), default=0)
    rows = []
    lengths = []
    for text, prompt in zip(texts, prompts):
        if text is None or prompt is None:
            rows.append([0] * width)
            lengths.append(0)
        else:
            rows.append(list(text) + [0] * (width - len(text)))
            lengths.append(len(text))
    table = torch.tensor(rows, dtype=torch.int64, device=device)
    lengths = torch.tensor(lengths, dtype=torch.int64, device=device)
    prompts = torch.tensor(
        [prompt if prompt is not None else 0 for prompt in prompts],
        dtype=torch.int64,
        device=device,
    )
    built = (table, lengths, prompts, texts)
    cache[0], cache[1] = key, built
    return built


def install(scheduler) -> str | None:
    """Wrap DSpark's draft proposal and accept hook points when present."""
    worker = getattr(scheduler, "draft_worker", None)
    if worker is None:
        return None
    if getattr(worker, _INSTALLED_ATTR, False):
        key = getattr(worker, _KEY_ATTR, None)
        return key if isinstance(key, str) and key else None
    proposer = getattr(worker, "_proposer", None)
    executor = getattr(worker, "_verify_executor", None)
    propose = getattr(proposer, "propose", None)
    finalize = getattr(executor, "accept_and_finalize", None)
    if not (callable(propose) and callable(finalize)):
        return None

    state = {"pending": None, "cache": [None, None]}

    def proposing(*args, **kwargs):
        state["pending"] = None
        made = propose(*args, **kwargs)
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
        if len(reqs) < bs:
            return made
        torch = compat.torch()
        device = drafts.device
        built = _batch_table(torch, list(reqs)[:bs], device, state["cache"])
        if built is None:
            return made
        table, lengths, prompts, _ = built
        prefix_lens = getattr(batch, "seq_lens", None)
        if prefix_lens is None:
            return made
        if not hasattr(prefix_lens, "to"):
            prefix_lens = torch.tensor(prefix_lens, dtype=torch.int64, device=device)
        else:
            prefix_lens = prefix_lens.to(device=device, dtype=torch.int64)
        if prefix_lens.numel() < bs:
            return made
        prefix_lens = prefix_lens[:bs]
        next_pos = prefix_lens - prompts + 1
        next_pos = torch.where(lengths > 1, next_pos, torch.ones_like(next_pos))

        width = drafts.shape[1]
        cols = torch.arange(width, dtype=torch.int64, device=device)
        places = next_pos[:, None] + cols[None, :]
        valid = (places >= 1) & (places < lengths[:, None])
        safe = torch.where(valid, places, torch.zeros_like(places))
        gathered = table.gather(1, safe)
        forced = torch.where(valid, gathered.to(drafts.dtype), drafts)
        drafts.copy_(forced)
        verify_ids = getattr(made, "verify_ids", None)
        if (
            verify_ids is not None
            and getattr(verify_ids, "ndim", 0) == 2
            and verify_ids.shape[0] >= bs
        ):
            fold_cols = min(width, verify_ids.shape[1] - 1)
            if fold_cols > 0:
                verify_ids[:bs, 1 : 1 + fold_cols].copy_(
                    forced[:, :fold_cols].to(verify_ids.dtype)
                )
        state["pending"] = {
            "bs": bs,
            "table": table,
            "lengths": lengths,
            "next_pos": next_pos,
            "rows": getattr(batch, "req_pool_indices", None),
        }
        return made

    def finalizing(*args, **kwargs):
        accept = finalize(*args, **kwargs)
        pending = state["pending"]
        state["pending"] = None
        if pending is None or accept is None:
            return accept
        torch = compat.torch()
        bs = pending["bs"]
        table = pending["table"]
        lengths = pending["lengths"]
        next_pos = pending["next_pos"]
        device = table.device
        kept_raw = getattr(accept, "num_correct_drafts", None)
        if kept_raw is None:
            return accept
        if hasattr(kept_raw, "reshape"):
            kept = kept_raw.reshape(-1)[:bs].to(device=device, dtype=torch.int64)
        else:
            kept = torch.tensor(kept_raw, dtype=torch.int64, device=device)[:bs]
        if kept.numel() < bs:
            return accept

        bonus = getattr(accept, "bonus_tokens", None)
        forced_bonus = None
        if bonus is not None:
            bonus_view = bonus if bonus.ndim == 1 else bonus.reshape(-1)
            if bonus_view.numel() >= bs:
                bonus_cols = bonus_view[:bs]
                bonus_places = next_pos + kept
                bonus_valid = (bonus_places >= 1) & (bonus_places < lengths)
                bonus_safe = torch.where(
                    bonus_valid, bonus_places, torch.zeros_like(bonus_places)
                )
                bonus_text = table.gather(1, bonus_safe[:, None]).squeeze(1)
                forced_bonus = torch.where(
                    bonus_valid,
                    bonus_text.to(bonus_cols.dtype),
                    bonus_cols,
                )
                bonus_cols.copy_(forced_bonus)

        tokens = getattr(accept, "tokens", None)
        if tokens is not None and tokens.numel() >= bs:
            if tokens.ndim == 1 and tokens.shape[0] >= bs:
                row_tokens = tokens[:bs].view(bs, 1)
            elif tokens.ndim == 2 and tokens.shape[0] >= bs:
                row_tokens = tokens[:bs]
            else:
                row_tokens = None
            if row_tokens is not None and row_tokens.shape[1] > 0:
                cols = torch.arange(
                    row_tokens.shape[1], dtype=torch.int64, device=row_tokens.device
                )
                places = next_pos[:, None] + cols[None, :]
                committed = cols[None, :] <= kept[:, None]
                valid = (
                    (places >= 1)
                    & (places < lengths[:, None])
                    & committed
                )
                safe = torch.where(valid, places, torch.zeros_like(places))
                gathered = table.gather(1, safe)
                forced_tokens = torch.where(
                    valid, gathered.to(row_tokens.dtype), row_tokens
                )
                row_tokens.copy_(forced_tokens)

        output_tokens = None
        epilogue = getattr(executor, "verify_epilogue", None)
        relay = getattr(epilogue, "future_relay", None)
        output_tokens = getattr(relay, "output_tokens", None)
        if output_tokens is not None and forced_bonus is not None:
            rows = pending.get("rows")
            if rows is None:
                rows = torch.arange(bs, dtype=torch.int64, device=output_tokens.device)
            elif hasattr(rows, "numel"):
                rows = rows[:bs].to(device=output_tokens.device, dtype=torch.int64)
            else:
                rows = torch.tensor(
                    list(rows)[:bs], dtype=torch.int64, device=output_tokens.device
                )
            if rows.numel() >= bs:
                output_tokens[rows] = forced_bonus.to(
                    device=output_tokens.device, dtype=output_tokens.dtype
                )
        return accept

    proposer.propose = proposing
    executor.accept_and_finalize = finalizing
    setattr(worker, _INSTALLED_ATTR, True)
    setattr(worker, _KEY_ATTR, REPLAY_TEXT_KEY)
    return REPLAY_TEXT_KEY
