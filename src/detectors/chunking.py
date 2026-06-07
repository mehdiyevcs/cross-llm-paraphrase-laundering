"""Chunk-then-aggregate inference for 512-token detectors.

The v5 detector matrix has six transformer detectors capped at 512 tokens
plus one Longformer-large at 4096 tokens. The 512-token detectors process
long articles by splitting into non-overlapping 512-token windows and
mean-pooling per-chunk fake-class probabilities. Longformer-large runs
native and serves as a chunking validator.

This module exposes:
    tokenize_to_chunks(text, tokenizer, window_size, stride) -> list[BatchEncoding]
    aggregate_chunk_probs(probs, method) -> float
    score_long_text(text, tokenizer, model, ...) -> float
"""

from __future__ import annotations

from typing import Literal

import torch
from torch.nn import functional as F


AggregationMethod = Literal["mean", "max"]


def tokenize_to_chunks(
    text: str,
    tokenizer,
    window_size: int = 512,
    stride: int = 512,
    max_chunks: int | None = None,
) -> list[dict]:
    """Split text into non-overlapping (or strided) 512-token chunks.

    Returns a list of dict payloads suitable for batched model input,
    each containing input_ids and attention_mask tensors.
    """
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=False,
    )
    input_ids = encoded["input_ids"][0]
    n_tokens = input_ids.size(0)

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer must provide cls_token_id and sep_token_id.")

    content_window = window_size - 2

    chunks: list[dict] = []
    start = 0
    while start < n_tokens:
        end = min(start + content_window, n_tokens)
        body = input_ids[start:end]
        padded = torch.cat([
            torch.tensor([cls_id]),
            body,
            torch.tensor([sep_id]),
        ])
        attn = torch.ones_like(padded)
        if padded.size(0) < window_size:
            pad_len = window_size - padded.size(0)
            padded = F.pad(padded, (0, pad_len), value=tokenizer.pad_token_id or 0)
            attn = F.pad(attn, (0, pad_len), value=0)
        chunks.append({"input_ids": padded, "attention_mask": attn})
        if max_chunks is not None and len(chunks) >= max_chunks:
            break
        if end == n_tokens:
            break
        start += stride

    return chunks


def aggregate_chunk_probs(
    probs: list[float],
    method: AggregationMethod = "mean",
) -> float:
    """Aggregate per-chunk fake-class probabilities into an article score."""
    if not probs:
        raise ValueError("probs must be non-empty")
    if method == "mean":
        return sum(probs) / len(probs)
    if method == "max":
        return max(probs)
    raise ValueError(f"unknown aggregation method: {method!r}")


@torch.no_grad()
def score_long_text(
    text: str,
    tokenizer,
    model,
    device: str = "cuda",
    window_size: int = 512,
    stride: int = 512,
    aggregation: AggregationMethod = "mean",
    batch_size: int = 8,
    fake_class_index: int = 1,
) -> float:
    """Score one article. Returns the aggregated fake-class probability."""
    chunks = tokenize_to_chunks(text, tokenizer, window_size, stride)
    if not chunks:
        return 0.0

    model.eval()
    fake_probs: list[float] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        input_ids = torch.stack([c["input_ids"] for c in batch]).to(device)
        attention_mask = torch.stack([c["attention_mask"] for c in batch]).to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits, dim=-1)
        for row in probs:
            fake_probs.append(float(row[fake_class_index].item()))

    return aggregate_chunk_probs(fake_probs, aggregation)
