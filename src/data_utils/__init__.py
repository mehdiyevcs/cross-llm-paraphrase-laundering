"""Shared data utilities used by the v5 dataset fetchers.

Modules:
    preprocessing - URL/publisher/dateline stripping, whitespace normalisation
    sampling      - stratified-on-length-quartile sampling with fixed seed
    manifest      - manifest.json writer with the v5 schema
"""

from src.data_utils.preprocessing import (
    strip_urls,
    strip_publisher,
    strip_dateline,
    normalise_whitespace,
    preprocess_article,
)
from src.data_utils.sampling import (
    stratified_sample,
    train_val_test_split,
)
from src.data_utils.manifest import (
    write_manifest,
    write_articles,
    write_splits,
)

__all__ = [
    "strip_urls",
    "strip_publisher",
    "strip_dateline",
    "normalise_whitespace",
    "preprocess_article",
    "stratified_sample",
    "train_val_test_split",
    "write_manifest",
    "write_articles",
    "write_splits",
]
