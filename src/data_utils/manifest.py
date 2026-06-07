"""Manifest, articles, and splits writers for v5 dataset outputs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_manifest(
    out_path: Path,
    benchmark: str,
    seed: int,
    n_real: int,
    n_fake: int,
    n_real_after_filter: int,
    n_fake_after_filter: int,
    excluded_counts: dict[str, int],
    length_filter: dict[str, int],
    source_info: dict[str, Any],
    splits_distribution: dict[str, dict[str, int]],
    extra: dict[str, Any] | None = None,
) -> None:
    manifest: dict[str, Any] = {
        "benchmark": benchmark,
        "version": "v5",
        "created_at": _now(),
        "seed": seed,
        "n_real_target": n_real,
        "n_fake_target": n_fake,
        "n_real_sampled": n_real_after_filter,
        "n_fake_sampled": n_fake_after_filter,
        "length_filter": length_filter,
        "excluded_counts": excluded_counts,
        "source_info": source_info,
        "splits_distribution": splits_distribution,
    }
    if extra:
        manifest.update(extra)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def write_articles(out_path: Path, articles: list[dict]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for art in articles:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")


def write_splits(out_dir: Path, splits: dict[str, list[dict]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        path = out_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
