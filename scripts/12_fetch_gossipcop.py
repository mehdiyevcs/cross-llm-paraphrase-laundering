"""Fetch FakeNewsNet GossipCop subset for v5.

Source: pre-crawled mirror Jinyan1/GossipCop on HuggingFace, which exposes
the GossipCop branch of Shu et al. (2020) FakeNewsNet with body texts
already crawled. Two parquet files: HF (4084 fake) and HR (8168 real),
schema {id, text, title, description}. Stored locally at:

    Experiment/data/GossipCop/gossipcop_fake.parquet
    Experiment/data/GossipCop/gossipcop_real.parquet

Apply shared preprocessing, 250-1500 word length filter, stratified
quartile sample to 1000+1000, 70/10/20 splits, seed=42. Write to
data/sources/gossipcop/.

Usage:
    python scripts/12_fetch_gossipcop.py
    python scripts/12_fetch_gossipcop.py --fake_parquet PATH --real_parquet PATH
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import (  # noqa: E402
    preprocess_article,
    stratified_sample,
    train_val_test_split,
    write_manifest,
    write_articles,
    write_splits,
)
from src.data_utils.preprocessing import length_passes_filter, word_count  # noqa: E402

BENCHMARK = "gossipcop"
SEED = 42
N_PER_LABEL = 1000
MIN_WORDS = 250
MAX_WORDS = 1500
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10
TEST_FRAC = 0.20

LABEL_MAP = {"real": 0, "fake": 1}

PUBLISHERS = [
    "GossipCop", "TMZ", "People", "US Weekly", "Entertainment Tonight",
    "Variety", "Hollywood Reporter", "Page Six", "E! News", "Daily Mail",
    "Buzzfeed", "Eonline", "E!", "OK!", "Reuters", "AP", "CNN", "BBC",
]

DEFAULT_FAKE = PROJECT_ROOT / "data" / "GossipCop" / "gossipcop_fake.parquet"
DEFAULT_REAL = PROJECT_ROOT / "data" / "GossipCop" / "gossipcop_real.parquet"

OUT_DIR = PROJECT_ROOT / "data" / "sources" / BENCHMARK
ARTICLES_PATH = OUT_DIR / "articles.jsonl"
MANIFEST_PATH = OUT_DIR / "manifest.json"
SPLITS_DIR = OUT_DIR / "splits"

REFERENCE = "FakeNewsNet GossipCop (Shu et al. 2020), pre-crawled mirror Jinyan1/GossipCop on HuggingFace"


def _info(msg: str) -> None:
    print(f"[12_fetch_gossipcop] {msg}", file=sys.stderr)


def _error(msg: str) -> None:
    print(f"[12_fetch_gossipcop] ERROR: {msg}", file=sys.stderr)


def _read_split(parquet_path: Path, label_class: str) -> list[dict]:
    df = pd.read_parquet(parquet_path)
    out: list[dict] = []
    for idx, row in df.iterrows():
        text = row.get("text", "")
        title = row.get("title", "")
        rid = row.get("id", idx)
        if not isinstance(text, str):
            text = "" if pd.isna(text) else str(text)
        if not isinstance(title, str):
            title = "" if pd.isna(title) else str(title)
        out.append({
            "raw_text": text,
            "raw_title": title,
            "upstream_id": str(rid),
            "label_class": label_class,
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch GossipCop for v5 from the Jinyan1/GossipCop HF mirror.")
    parser.add_argument("--fake_parquet", type=str, default=str(DEFAULT_FAKE),
                        help=f"Path to fake parquet (default: {DEFAULT_FAKE.relative_to(PROJECT_ROOT)}).")
    parser.add_argument("--real_parquet", type=str, default=str(DEFAULT_REAL),
                        help=f"Path to real parquet (default: {DEFAULT_REAL.relative_to(PROJECT_ROOT)}).")
    parser.add_argument("--rerun", action="store_true",
                        help="Ignore existing outputs and start fresh.")
    args = parser.parse_args()

    fake_path = Path(args.fake_parquet) if Path(args.fake_parquet).is_absolute() else (PROJECT_ROOT / args.fake_parquet)
    real_path = Path(args.real_parquet) if Path(args.real_parquet).is_absolute() else (PROJECT_ROOT / args.real_parquet)
    for p, lbl in [(fake_path, "fake"), (real_path, "real")]:
        if not p.exists():
            _error(f"--{lbl}_parquet does not exist: {p}")
            return 2

    if args.rerun:
        for stale in (ARTICLES_PATH, MANIFEST_PATH):
            if stale.exists():
                stale.unlink()
        for split_name in ("train", "val", "test"):
            sp = SPLITS_DIR / f"{split_name}.jsonl"
            if sp.exists():
                sp.unlink()

    _info(f"reading fake: {fake_path}")
    _info(f"reading real: {real_path}")
    raw_rows = _read_split(fake_path, "fake") + _read_split(real_path, "real")
    _info(f"raw rows total: {len(raw_rows)}")

    excluded = {
        "missing_text": 0, "too_short": 0, "too_long": 0, "duplicate_id": 0,
    }
    seen_text_hash: set[str] = set()
    seen_ids: set[str] = set()
    kept: list[dict] = []
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for row in raw_rows:
        if not row["raw_text"].strip():
            excluded["missing_text"] += 1
            continue
        cleaned_text = preprocess_article(row["raw_text"], publishers=PUBLISHERS)
        cleaned_title = preprocess_article(row["raw_title"], publishers=PUBLISHERS)

        n_words = word_count(cleaned_text)
        if n_words < MIN_WORDS:
            excluded["too_short"] += 1
            continue
        if n_words > MAX_WORDS:
            excluded["too_long"] += 1
            continue
        if not length_passes_filter(cleaned_text, MIN_WORDS, MAX_WORDS):
            excluded["too_short"] += 1
            continue

        text_hash = str(hash(cleaned_text[:1024]))
        if text_hash in seen_text_hash:
            excluded["duplicate_id"] += 1
            continue
        seen_text_hash.add(text_hash)

        label_class = row["label_class"]
        record_id = f"{BENCHMARK}:{label_class}:{row['upstream_id']}"
        if record_id in seen_ids:
            excluded["duplicate_id"] += 1
            continue
        seen_ids.add(record_id)

        kept.append({
            "id": record_id,
            "text": cleaned_text,
            "title": cleaned_title,
            "label": LABEL_MAP[label_class],
            "source": "gossipcop",
            "label_class": label_class,
            "word_count": n_words,
            "meta": {"upstream_id": row["upstream_id"]},
        })

    _info(f"kept {len(kept)} after preprocessing and length filter ({MIN_WORDS}-{MAX_WORDS} words)")
    for reason, count in excluded.items():
        if count:
            _info(f"excluded[{reason}] = {count}")

    real_pool = [r for r in kept if r["label"] == LABEL_MAP["real"]]
    fake_pool = [r for r in kept if r["label"] == LABEL_MAP["fake"]]
    _info(f"pool sizes -- real: {len(real_pool)}  fake: {len(fake_pool)}")

    target_per_label = min(N_PER_LABEL, len(real_pool), len(fake_pool))
    fell_back = target_per_label < N_PER_LABEL
    if fell_back:
        _info(f"WARNING: cannot reach {N_PER_LABEL} per label; falling back to {target_per_label} per label.")

    sampled = stratified_sample(kept, n_per_label=target_per_label, seed=SEED,
                                label_key="label", length_key="word_count")
    n_real = sum(1 for r in sampled if r["label"] == LABEL_MAP["real"])
    n_fake = sum(1 for r in sampled if r["label"] == LABEL_MAP["fake"])
    _info(f"sampled {n_real} real + {n_fake} fake")

    splits = train_val_test_split(sampled, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC,
                                  test_frac=TEST_FRAC, seed=SEED, label_key="label")

    splits_distribution = {
        name: {
            "n_real": sum(1 for r in items if r["label"] == LABEL_MAP["real"]),
            "n_fake": sum(1 for r in items if r["label"] == LABEL_MAP["fake"]),
            "total": len(items),
        }
        for name, items in splits.items()
    }

    write_articles(ARTICLES_PATH, sampled)
    write_splits(SPLITS_DIR, splits)
    write_manifest(
        MANIFEST_PATH,
        benchmark=BENCHMARK,
        seed=SEED,
        n_real=N_PER_LABEL,
        n_fake=N_PER_LABEL,
        n_real_after_filter=n_real,
        n_fake_after_filter=n_fake,
        excluded_counts=excluded,
        length_filter={"min_words": MIN_WORDS, "max_words": MAX_WORDS},
        source_info={
            "reference": REFERENCE,
            "method": "parquet_mirror",
            "fake_parquet": str(fake_path.relative_to(PROJECT_ROOT) if fake_path.is_relative_to(PROJECT_ROOT) else fake_path),
            "real_parquet": str(real_path.relative_to(PROJECT_ROOT) if real_path.is_relative_to(PROJECT_ROOT) else real_path),
            "hf_mirror": "Jinyan1/GossipCop",
            "fetched_at": fetched_at,
            "fell_back_to_smaller_n": fell_back,
        },
        splits_distribution=splits_distribution,
    )

    summary = {
        "benchmark": BENCHMARK,
        "articles_written": len(sampled),
        "n_real": n_real,
        "n_fake": n_fake,
        "excluded": excluded,
        "splits": {k: len(v) for k, v in splits.items()},
        "out_dir": str(OUT_DIR.relative_to(PROJECT_ROOT)),
        "fell_back_to_smaller_n": fell_back,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
