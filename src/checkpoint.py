"""Checkpoint and progress utilities for resumable pipeline scripts.

Every long-running v5 script (V0 generation, laundering, factuality
judging, detector evaluation, LLM-as-detector) writes one JSONL line per
processed item to a checkpoint file. On startup the script reads the
checkpoint, skips items that already have a record, and appends new ones.

Progress is summarised to a sibling progress.json file every N items
(default 50) or every M seconds (default 60).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_completed_ids(checkpoint_path: Path, id_field: str = "id") -> set[str]:
    """Read a JSONL checkpoint and return the set of completed item IDs."""
    if not checkpoint_path.exists():
        return set()
    completed: set[str] = set()
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if id_field in obj:
                completed.add(str(obj[id_field]))
    return completed


def append_checkpoint(checkpoint_path: Path, record: dict[str, Any]) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class ProgressTracker:
    """Track totals and write progress.json periodically."""

    task_id: str
    progress_path: Path
    total_target: int
    update_every_n: int = 50
    update_every_s: float = 60.0
    completed: int = 0
    skipped: int = 0
    failed: int = 0
    refused: int = 0
    flagged: int = 0
    started_at: str = field(default_factory=_now)
    last_update_at: str = field(default_factory=_now)
    _since_last_update: int = 0
    _last_update_time: float = field(default_factory=time.monotonic)

    def add_completed(self, n: int = 1) -> None:
        self.completed += n
        self._maybe_flush(n)

    def add_skipped(self, n: int = 1) -> None:
        self.skipped += n
        self._maybe_flush(n)

    def add_failed(self, n: int = 1) -> None:
        self.failed += n
        self._maybe_flush(n)

    def add_refused(self, n: int = 1) -> None:
        self.refused += n
        self._maybe_flush(n)

    def add_flagged(self, n: int = 1) -> None:
        self.flagged += n
        self._maybe_flush(n)

    def _maybe_flush(self, n: int) -> None:
        self._since_last_update += n
        if self._since_last_update >= self.update_every_n:
            self.flush()
            return
        if time.monotonic() - self._last_update_time >= self.update_every_s:
            self.flush()

    def flush(self) -> None:
        self.last_update_at = _now()
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task_id": self.task_id,
            "total_target": self.total_target,
            "completed": self.completed,
            "skipped_already_done": self.skipped,
            "failed": self.failed,
            "refused": self.refused,
            "flagged_anomalies": self.flagged,
            "started_at": self.started_at,
            "last_update_at": self.last_update_at,
        }
        with open(self.progress_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        self._since_last_update = 0
        self._last_update_time = time.monotonic()


def iter_unprocessed(
    items: Iterable[dict],
    completed_ids: set[str],
    id_field: str = "id",
) -> Iterable[dict]:
    """Yield items whose id_field value is not in completed_ids."""
    for item in items:
        if str(item.get(id_field)) not in completed_ids:
            yield item
