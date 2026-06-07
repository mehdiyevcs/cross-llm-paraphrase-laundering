"""Stratified sampling with fixed seed.

The v5 plan samples N real plus N fake per benchmark, stratified on length
quartile. Length quartiles are computed per label so the two halves remain
balanced after sampling.
"""

from __future__ import annotations

import random
from typing import Sequence


def _quartile_bin(value: float, q1: float, q2: float, q3: float) -> int:
    if value < q1:
        return 0
    if value < q2:
        return 1
    if value < q3:
        return 2
    return 3


def _compute_quartiles(values: Sequence[float]) -> tuple[float, float, float]:
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 0:
        return (0.0, 0.0, 0.0)
    q1 = sorted_vals[n // 4]
    q2 = sorted_vals[n // 2]
    q3 = sorted_vals[(3 * n) // 4]
    return q1, q2, q3


def stratified_sample(
    items: list[dict],
    n_per_label: int,
    seed: int,
    label_key: str = "label",
    length_key: str = "word_count",
) -> list[dict]:
    """Sample n_per_label items per label, stratified across length quartiles.

    Each label class is divided into 4 length-quartile buckets; n_per_label/4
    items are drawn uniformly from each bucket with the given seed.

    If a bucket has fewer items than the per-bucket target, the deficit is
    redistributed proportionally to over-supplied buckets in the same label.
    """
    rng = random.Random(seed)

    labels = sorted({item[label_key] for item in items})
    sampled: list[dict] = []

    for label in labels:
        same_label = [it for it in items if it[label_key] == label]
        lengths = [it[length_key] for it in same_label]
        q1, q2, q3 = _compute_quartiles(lengths)
        buckets: list[list[dict]] = [[], [], [], []]
        for it in same_label:
            buckets[_quartile_bin(it[length_key], q1, q2, q3)].append(it)

        per_bucket_target = n_per_label // 4
        first_pass: list[dict] = []
        leftovers_by_bucket: list[list[dict]] = []
        for b in buckets:
            rng.shuffle(b)
            take = min(per_bucket_target, len(b))
            first_pass.extend(b[:take])
            leftovers_by_bucket.append(b[take:])

        deficit = n_per_label - len(first_pass)
        if deficit > 0:
            pool = [it for sublist in leftovers_by_bucket for it in sublist]
            rng.shuffle(pool)
            first_pass.extend(pool[:deficit])

        sampled.extend(first_pass)

    return sampled


def train_val_test_split(
    items: list[dict],
    train_frac: float = 0.70,
    val_frac: float = 0.10,
    test_frac: float = 0.20,
    seed: int = 42,
    label_key: str = "label",
) -> dict[str, list[dict]]:
    """Stratified split on label. Returns dict with keys train, val, test."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1.0")

    rng = random.Random(seed)
    labels = sorted({item[label_key] for item in items})
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for label in labels:
        same_label = [it for it in items if it[label_key] == label]
        rng.shuffle(same_label)
        n = len(same_label)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        splits["train"].extend(same_label[:n_train])
        splits["val"].extend(same_label[n_train:n_train + n_val])
        splits["test"].extend(same_label[n_train + n_val:])

    for k in splits:
        rng.shuffle(splits[k])

    return splits
