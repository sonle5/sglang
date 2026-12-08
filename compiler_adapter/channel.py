"""What the ranks publish to files: forward progress and reload records."""

from __future__ import annotations

import json
from pathlib import Path


def read_forward_progress(output_dir, ranks) -> dict:
    """Each rank's counter, write time, idle state and pause flag."""
    directory = Path(output_dir) / "progress"
    counters = {}
    for rank in ranks:
        path = directory / f"rank-{rank}.json"
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if record.get("rank") != rank:
            continue
        counters[rank] = (
            record.get("poll"),
            record.get("forward_ct"),
            record.get("monotonic_ns"),
            record.get("idle"),
            record.get("paused"),
        )
    return counters


def collect_ranks(directory: Path, expected: int) -> tuple[list, list]:
    """The records found under one attempt, and the ranks missing."""
    records = [
        json.loads(path.read_text()) for path in sorted(directory.glob("rank-*.json"))
    ]
    seen = {record["rank"] for record in records}
    return records, [rank for rank in range(expected) if rank not in seen]
