"""Fetch WELFake article-level corpus for v5.

Source: Verma, Mishra & Gandhi 2021. Single CSV release on Kaggle and
Zenodo (DOI 10.5281/zenodo.4561253). Default file path:
    Experiment/data/WELFake/WELFake_Dataset.csv

Upstream label encoding is 1=real, 0=fake. The fetcher inverts to the
v5 internal convention 0=real, 1=fake.

    !!! LABEL CORRECTION (revision) !!!
    The "1=real, 0=fake" assumption above is FALSE for this corpus. In
    WELFake_Dataset.csv upstream 0 is REAL (21,266 of 21,282 "(Reuters)"
    articles carry upstream 0; all 6,081 hyperpartisan "Featured image via"
    articles carry 1). This script is retained AS ORIGINALLY RUN for
    provenance; the labels are corrected IN PLACE, without resampling, by
    scripts/14_relabel_welfake.py. Do NOT "fix" the mapping here — changing
    the label field re-orders the shared RNG stream in stratified_sample()
    and would draw a different corpus, invalidating the human baseline.
    See scripts/14_relabel_welfake.py and human_study/ for the correction and
    its (AUROC-invariant) effect. GossipCop and IFND are unaffected.

Usage:
    python scripts/11_fetch_welfake.py
    python scripts/11_fetch_welfake.py --csv Experiment/data/WELFake/WELFake_Dataset.csv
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

BENCHMARK = "welfake"
SEED = 42
N_PER_LABEL = 1000
MIN_WORDS = 250
MAX_WORDS = 1500
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10
TEST_FRAC = 0.20

LABEL_MAP = {"real": 0, "fake": 1}

PUBLISHERS = [
    "Reuters", "AP", "Associated Press", "BBC", "CNN", "MSNBC", "Fox News",
    "The New York Times", "The Washington Post", "Bloomberg", "USA Today",
    "Breitbart", "InfoWars", "Politico", "The Hill", "BuzzFeed",
]

DEFAULT_CSV = PROJECT_ROOT / "data" / "WELFake" / "WELFake_Dataset.csv"
OUT_DIR = PROJECT_ROOT / "data" / "sources" / BENCHMARK
ARTICLES_PATH = OUT_DIR / "articles.jsonl"
MANIFEST_PATH = OUT_DIR / "manifest.json"
SPLITS_DIR = OUT_DIR / "splits"

REFERENCE = "Verma, Mishra & Gandhi 2021 (Kaggle / Zenodo 10.5281/zenodo.4561253)"


def _info(msg: str) -> None:
    print(f"[11_fetch_welfake] {msg}", file=sys.stderr)


def _error(msg: str) -> None:
    print(f"[11_fetch_welfake] ERROR: {msg}", file=sys.stderr)


def _normalise_label(upstream_label) -> int | None:
    """Upstream label space: 1=real, 0=fake. Invert to internal 0=real, 1=fake.
    Returns None for unparseable values (logged as excluded).

    NOTE (revision): the "1=real, 0=fake" assumption is FALSE — upstream 0 is
    real. This mapping is kept as-run for provenance; the corrected labels are
    produced by scripts/14_relabel_welfake.py (in-place relabel, no resample).
    """
    if pd.isna(upstream_label):
        return None
    try:
        v = int(upstream_label)
    except (TypeError, ValueError):
        return None
    if v == 1:
        return LABEL_MAP["real"]
    if v == 0:
        return LABEL_MAP["fake"]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch WELFake article-level corpus for v5.")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV),
                        help=f"Path to WELFake_Dataset.csv (default: {DEFAULT_CSV.relative_to(PROJECT_ROOT)}).")
    parser.add_argument("--rerun", action="store_true",
                        help="Ignore existing outputs and start fresh.")
    args = parser.parse_args()

    csv_path = Path(args.csv) if Path(args.csv).is_absolute() else (PROJECT_ROOT / args.csv)
    if not csv_path.exists():
        _error(f"--csv does not exist: {csv_path}\nPlace the Kaggle WELFake_Dataset.csv there.")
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
    df = pd.read_csv(csv_path)
    _info(f"raw rows: {len(df)}; columns: {list(df.columns)}")

    title_col = "title" if "title" in df.columns else None
    text_col = "text" if "text" in df.columns else None
    label_col = "label" if "label" in df.columns else None
    if not text_col or not label_col:
        _error(f"expected columns 'text' and 'label' in CSV; got {list(df.columns)}")
        return 2

    excluded = {
        "bad_label": 0,
        "missing_text": 0,
        "too_short": 0,
        "too_long": 0,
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

        raw_title = row[title_col] if title_col else ""
        if not isinstance(raw_title, str):
            raw_title = ""

        cleaned_text = preprocess_article(raw_text, publishers=PUBLISHERS)
        cleaned_title = preprocess_article(raw_title, publishers=PUBLISHERS)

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

        label_class = "real" if internal_label == LABEL_MAP["real"] else "fake"
        record_id = f"{BENCHMARK}:{label_class}:{idx}"

        kept.append({
            "id": record_id,
            "text": cleaned_text,
            "title": cleaned_title,
            "label": internal_label,
            "source": "welfake",
            "label_class": label_class,
            "word_count": n_words,
            "meta": {"row_index": int(idx)},
        })

    _info(f"kept {len(kept)} after preprocessing and length filter ({MIN_WORDS}-{MAX_WORDS} words)")
    for reason, count in excluded.items():
        if count:
            _info(f"excluded[{reason}] = {count}")

    sampled = stratified_sample(kept, n_per_label=N_PER_LABEL, seed=SEED,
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
            "method": "single_csv",
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT) if csv_path.is_relative_to(PROJECT_ROOT) else csv_path),
            "fetched_at": fetched_at,
            "upstream_label_map": {"real": 1, "fake": 0},
            "label_inverted_to_v5": True,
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
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
