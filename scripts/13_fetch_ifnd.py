"""Fetch IFND (Indian Fake News Dataset) for v5.

Source: Sharma & Sharma 2022, Kaggle release. Default file path:
    Experiment/data/IFND/IFND.csv

Schema varies by Kaggle mirror; the fetcher detects columns by name and
tolerates label encodings in {"TRUE"/"FALSE", "Genuine"/"Fake", 1/0,
"True"/"False"}. The `Statement` column (or its closest match) is the
article body. There is no separate title column; the title is derived
from the first sentence of Statement, truncated to 200 chars.

Many IFND rows are claim-style and short. Expect heavy attrition under
the 250-word filter. If <1000 per label remain, the fetcher writes
whatever it has and logs the shortfall in the manifest.

Usage:
    python scripts/13_fetch_ifnd.py
    python scripts/13_fetch_ifnd.py --csv Experiment/data/IFND/IFND.csv
    python scripts/13_fetch_ifnd.py --min_words 100   # relaxed floor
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

BENCHMARK = "ifnd"
SEED = 42
N_PER_LABEL = 1000
# IFND default floor is 15 words (claim-level dataset; median Statement is
# 12 words, max 54). At floor=15, pool sizes are real=7601, fake=6653, so
# the v5 1000-per-label target is reachable. Above floor=15 the real pool
# collapses (123 at floor=20). Articles are claim-style, not article-level.
MIN_WORDS = 15
MAX_WORDS = 1500
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10
TEST_FRAC = 0.20

LABEL_MAP = {"real": 0, "fake": 1}

PUBLISHERS = [
    "PTI", "ANI", "IANS", "The Times of India", "Times of India",
    "Hindustan Times", "The Hindu", "NDTV", "India Today", "Republic World",
    "News18", "ZEE News", "Reuters", "BBC", "AP",
]

DEFAULT_CSV = PROJECT_ROOT / "data" / "IFND" / "IFND.csv"
OUT_DIR = PROJECT_ROOT / "data" / "sources" / BENCHMARK
ARTICLES_PATH = OUT_DIR / "articles.jsonl"
MANIFEST_PATH = OUT_DIR / "manifest.json"
SPLITS_DIR = OUT_DIR / "splits"

REFERENCE = "Sharma & Sharma 2022, IFND - Indian Fake News Dataset (Kaggle)"

TEXT_COL_CANDIDATES = ["Statement", "statement", "text", "Text", "news", "News", "Content", "content"]
LABEL_COL_CANDIDATES = ["Label", "label", "class", "Class"]
DATE_COL_CANDIDATES = ["Date", "date"]
CATEGORY_COL_CANDIDATES = ["Category", "category"]


def _info(msg: str) -> None:
    print(f"[13_fetch_ifnd] {msg}", file=sys.stderr)


def _error(msg: str) -> None:
    print(f"[13_fetch_ifnd] ERROR: {msg}", file=sys.stderr)


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _normalise_label(raw) -> int | None:
    """Map upstream label to internal v5 0=real, 1=fake. Returns None on bad value."""
    if pd.isna(raw):
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = int(raw)
        if v in (0, 1):
            # IFND Kaggle mirrors are inconsistent; the most common encoding
            # treats 1=Fake, 0=Real (matches v5 internal). We honour that.
            return v
        return None
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("fake", "false", "0_fake", "1", "spam", "rumour", "rumor"):
            return LABEL_MAP["fake"]
        if s in ("real", "true", "genuine", "0", "authentic"):
            return LABEL_MAP["real"]
        return None
    return None


def _derive_title(body: str, max_chars: int = 200) -> str:
    if not body:
        return ""
    first = body.split(".")[0].strip()
    return first[:max_chars]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch IFND for v5.")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV),
                        help=f"Path to IFND.csv (default: {DEFAULT_CSV.relative_to(PROJECT_ROOT)}).")
    parser.add_argument("--min_words", type=int, default=MIN_WORDS,
                        help=f"Min word count (default {MIN_WORDS}). IFND has many short rows; "
                             "relax with --min_words 100 if needed.")
    parser.add_argument("--max_words", type=int, default=MAX_WORDS,
                        help=f"Max word count (default {MAX_WORDS}).")
    parser.add_argument("--rerun", action="store_true",
                        help="Ignore existing outputs and start fresh.")
    args = parser.parse_args()

    csv_path = Path(args.csv) if Path(args.csv).is_absolute() else (PROJECT_ROOT / args.csv)
    if not csv_path.exists():
        _error(f"--csv does not exist: {csv_path}\nPlace the Kaggle IFND.csv there.")
        return 2

    min_words = int(args.min_words)
    max_words = int(args.max_words)
    if min_words >= max_words:
        _error(f"--min_words ({min_words}) must be < --max_words ({max_words})")
        return 2

    if args.rerun:
        for stale in (ARTICLES_PATH, MANIFEST_PATH):
            if stale.exists():
                stale.unlink()
        for split_name in ("train", "val", "test"):
            p = SPLITS_DIR / f"{split_name}.jsonl"
            if p.exists():
                p.unlink()

    _info(f"reading {csv_path}")
    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        # IFND mirrors sometimes use latin-1 encoding for Hindi-romanised tokens.
        df = pd.read_csv(csv_path, encoding="latin-1")
    _info(f"raw rows: {len(df)}; columns: {list(df.columns)}")

    text_col = _pick_column(df, TEXT_COL_CANDIDATES)
    label_col = _pick_column(df, LABEL_COL_CANDIDATES)
    date_col = _pick_column(df, DATE_COL_CANDIDATES)
    category_col = _pick_column(df, CATEGORY_COL_CANDIDATES)
    if not text_col or not label_col:
        _error(f"could not find a text column from {TEXT_COL_CANDIDATES} or a label column from "
               f"{LABEL_COL_CANDIDATES} in {list(df.columns)}")
        return 2
    _info(f"using text_col={text_col!r}, label_col={label_col!r}, "
          f"date_col={date_col!r}, category_col={category_col!r}")

    excluded = {
        "bad_label": 0, "missing_text": 0, "too_short": 0, "too_long": 0,
        "duplicate_id": 0,
    }
    seen_text_hash: set[str] = set()
    kept: list[dict] = []
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for idx, row in df.iterrows():
        internal_label = _normalise_label(row[label_col])
        if internal_label is None:
            excluded["bad_label"] += 1
            continue

        raw_text = row[text_col]
        if not isinstance(raw_text, str) or not raw_text.strip():
            excluded["missing_text"] += 1
            continue

        cleaned_text = preprocess_article(raw_text, publishers=PUBLISHERS)
        cleaned_title = _derive_title(cleaned_text)

        n_words = word_count(cleaned_text)
        if n_words < min_words:
            excluded["too_short"] += 1
            continue
        if n_words > max_words:
            excluded["too_long"] += 1
            continue
        if not length_passes_filter(cleaned_text, min_words, max_words):
            excluded["too_short"] += 1
            continue

        text_hash = str(hash(cleaned_text[:1024]))
        if text_hash in seen_text_hash:
            excluded["duplicate_id"] += 1
            continue
        seen_text_hash.add(text_hash)

        label_class = "real" if internal_label == LABEL_MAP["real"] else "fake"
        record_id = f"{BENCHMARK}:{label_class}:{idx}"

        meta: dict = {"row_index": int(idx)}
        if date_col and not pd.isna(row[date_col]):
            meta["date"] = str(row[date_col])
        if category_col and not pd.isna(row[category_col]):
            meta["category"] = str(row[category_col])

        kept.append({
            "id": record_id,
            "text": cleaned_text,
            "title": cleaned_title,
            "label": internal_label,
            "source": "ifnd",
            "label_class": label_class,
            "word_count": n_words,
            "meta": meta,
        })

    _info(f"kept {len(kept)} after preprocessing and length filter ({min_words}-{max_words} words)")
    for reason, count in excluded.items():
        if count:
            _info(f"excluded[{reason}] = {count}")

    real_pool = [r for r in kept if r["label"] == LABEL_MAP["real"]]
    fake_pool = [r for r in kept if r["label"] == LABEL_MAP["fake"]]
    _info(f"pool sizes -- real: {len(real_pool)}  fake: {len(fake_pool)}")

    target_per_label = min(N_PER_LABEL, len(real_pool), len(fake_pool))
    if target_per_label < N_PER_LABEL:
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
        length_filter={"min_words": min_words, "max_words": max_words},
        source_info={
            "reference": REFERENCE,
            "method": "single_csv",
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT) if csv_path.is_relative_to(PROJECT_ROOT) else csv_path),
            "text_col": text_col,
            "label_col": label_col,
            "fetched_at": fetched_at,
            "fell_back_to_smaller_n": target_per_label < N_PER_LABEL,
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
        "fell_back_to_smaller_n": target_per_label < N_PER_LABEL,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
