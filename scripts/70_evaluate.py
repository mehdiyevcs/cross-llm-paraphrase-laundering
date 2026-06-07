"""T14: detector evaluation, v5.

For each trained (detector, benchmark, seed) cell from T13, evaluates:
  (a) Same-benchmark baseline       HR_test vs HF_test
  (b) Same-benchmark laundered      HR_test vs preserved-AF for every cell
  (c) Cross-benchmark transfer      HR_test_B vs preserved-AF_B (CF R3 only)

Inference paths
---------------
  - HF detectors at max 512 tokens (bert*, roberta-large, distilbert):
      chunk-then-aggregate via src/detectors/chunking.py, mean-pool primary
      and max-pool supplementary (per pre-reg Appendix A.10).
  - Longformer-large: native 4096, single forward pass.
  - TF-IDF + LogReg: sklearn predict_proba on full text.

Metrics
-------
  Fake-class F1 (primary), accuracy, AUROC, fake-class precision/recall,
  with 1000-resample bootstrap 95% CIs (percentile method). Also stores
  per-article predictions so T17 can run McNemar's paired tests and
  BH-FDR across the full family.

Inputs
------
  data/detectors/{benchmark}/{arch}/seed{n}/       (T13 trained models)
  data/sources/{benchmark}/splits/test.jsonl       (HR + HF test pool)
  data/preserved/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/preserved.jsonl
                                                    (T9 dual-judge AF)

Outputs (per trained cell)
--------------------------
  results/eval/{trained_on}/{arch}/seed{n}/{eval_on}/results.json
    summary: per-eval-cell metrics with CIs.
  results/eval/{trained_on}/{arch}/seed{n}/{eval_on}/predictions.jsonl
    per-article rows: id, true_label, score_mean, score_max, pred, eval_cell.

Usage
-----
    python scripts/70_evaluate.py
        # evaluate every trained cell on every applicable eval cell

    python scripts/70_evaluate.py --detectors distilbert --benchmarks welfake
        # subset

    python scripts/70_evaluate.py --skip-transfer
        # skip cross-benchmark transfer cells (faster local debug)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _select_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Eval-cell enumeration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalCell:
    eval_benchmark: str
    prompt: str               # "baseline" | "v1_minimal" | "v2_preservation"
    v0_source: str            # "baseline" | "anchor" | "gpt" | "gemini"
    chain: str                # "baseline" | "cf" | "pm" | "wf"
    round_n: int              # 0 for baseline, otherwise 1/2/3

    @property
    def cell_id(self) -> str:
        if self.prompt == "baseline":
            return "baseline"
        return f"{self.prompt}/{self.v0_source}/{self.chain}/r{self.round_n}"


def _baseline_cell(eval_benchmark: str) -> EvalCell:
    return EvalCell(eval_benchmark, "baseline", "baseline", "baseline", 0)


def _enumerate_same_bench_cells(eval_benchmark: str) -> list[EvalCell]:
    out = [_baseline_cell(eval_benchmark)]
    for v0 in ["anchor", "gpt", "gemini"]:
        for chain in ["cf", "pm", "wf"]:
            for r in [1, 2, 3]:
                out.append(EvalCell(eval_benchmark, "v1_minimal", v0, chain, r))
    for v0 in ["anchor", "gpt", "gemini"]:
        for r in [1, 2, 3]:
            out.append(EvalCell(eval_benchmark, "v2_preservation", v0, "cf", r))
    return out


def _enumerate_transfer_cells(eval_benchmark: str) -> list[EvalCell]:
    """Cross-benchmark transfer (pre-reg sec. 13): CF R3 only."""
    return [EvalCell(eval_benchmark, "v1_minimal", v0, "cf", 3)
            for v0 in ["anchor", "gpt", "gemini"]]


# ---------------------------------------------------------------------------
# Data assembly per eval cell
# ---------------------------------------------------------------------------


def _concat_title_body(rec: dict) -> str:
    title = (rec.get("title") or "").strip()
    body = (rec.get("text") or rec.get("body") or "").strip()
    if title and body:
        return f"{title}\n\n{body}"
    return body or title


def _real_test_pool(eval_benchmark: str) -> list[dict]:
    path = REPO_ROOT / "data" / "sources" / eval_benchmark / "splits" / "test.jsonl"
    test = _load_jsonl(path)
    return [r for r in test if int(r["label"]) == 0]


def _build_eval_set(cell: EvalCell) -> tuple[list[str], list[int], list[str]]:
    real = _real_test_pool(cell.eval_benchmark)
    real_texts = [_concat_title_body(r) for r in real]
    real_ids = [f"hr:{r['id']}" for r in real]

    if cell.prompt == "baseline":
        path = REPO_ROOT / "data" / "sources" / cell.eval_benchmark / "splits" / "test.jsonl"
        test = _load_jsonl(path)
        fake = [r for r in test if int(r["label"]) == 1]
        fake_texts = [_concat_title_body(r) for r in fake]
        fake_ids = [f"hf:{r['id']}" for r in fake]
    else:
        path = (REPO_ROOT / "data" / "preserved" /
                cell.prompt / cell.v0_source / cell.eval_benchmark /
                cell.chain / f"r{cell.round_n}" / "preserved.jsonl")
        if not path.exists():
            return [], [], []
        af = _load_jsonl(path)
        fake_texts = [_concat_title_body(r) for r in af]
        fake_ids = [f"af:{r.get('laundered_id', '')}" for r in af]

    texts = real_texts + fake_texts
    labels = [0] * len(real_texts) + [1] * len(fake_texts)
    ids = real_ids + fake_ids
    return texts, labels, ids


# ---------------------------------------------------------------------------
# Phase 2 symmetric eval: laundered-AR (real) vs preserved-AF (fake).
# Both classes are AI-laundered, so the human-vs-AI style cue is removed and
# the detector is tested on veracity discrimination alone.
# ---------------------------------------------------------------------------


def _enumerate_symmetric_cells(eval_benchmark: str) -> list[EvalCell]:
    """One cell per (af_v0_source, chain, round) -- v1 prompt, R2/R3 only
    (preserved-AF exists for R2/R3). The negative class (laundered-AR) is
    shared across the three af_v0_source comparisons of a (chain, round)."""
    cells = []
    for v0 in ["anchor", "gpt", "gemini"]:
        for chain in ["cf", "pm", "wf"]:
            for r in [2, 3]:
                cells.append(EvalCell(eval_benchmark, "v1_minimal", v0, chain, r))
    return cells


def _laundered_accepted(path: Path) -> list[dict]:
    return [r for r in _load_jsonl(path) if r.get("status") == "accepted"]


def _build_symmetric_eval_set(cell: EvalCell) -> tuple[list[str], list[int], list[str]]:
    """Negative = laundered-AR for (benchmark, chain, round);
    Positive = preserved-AF for (v1_minimal, af_v0_source, benchmark, chain, round).

    AF is class-balanced down to the AR count (deterministic, seed 42) so each
    symmetric eval cell is 50/50 -- F1 and AUROC are then both directly
    comparable to the balanced HR-vs-HF baseline."""
    import random

    ar_path = (REPO_ROOT / "data" / "laundered" / "v1_minimal" / "ar" /
               cell.eval_benchmark / cell.chain / f"r{cell.round_n}" / "launder.jsonl")
    af_path = (REPO_ROOT / "data" / "preserved" / "v1_minimal" / cell.v0_source /
               cell.eval_benchmark / cell.chain / f"r{cell.round_n}" / "preserved.jsonl")
    if not ar_path.exists() or not af_path.exists():
        return [], [], []
    ar = _laundered_accepted(ar_path)
    af = _load_jsonl(af_path)
    if not ar or not af:
        return [], [], []

    # Balance: subsample both classes to n = min(len(ar), len(af)).
    n = min(len(ar), len(af))
    ar = sorted(ar, key=lambda r: str(r.get("id", "")))
    af = sorted(af, key=lambda r: str(r.get("laundered_id", "")))
    ar = random.Random(42).sample(ar, n)
    af = random.Random(42).sample(af, n)

    real_texts = [_concat_title_body(r) for r in ar]
    real_ids = [f"ar:{r.get('id', '')}" for r in ar]
    fake_texts = [_concat_title_body(r) for r in af]
    fake_ids = [f"af:{r.get('laundered_id', '')}" for r in af]
    texts = real_texts + fake_texts
    labels = [0] * len(real_texts) + [1] * len(fake_texts)
    ids = real_ids + fake_ids
    return texts, labels, ids


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def _load_detector(arch_key: str, cell_dir: Path, detector_cfg: dict):
    if detector_cfg["type"] == "classical":
        import joblib
        pipe = joblib.load(cell_dir / "tfidf_pipeline.joblib")
        return ("tfidf", pipe, None)
    if detector_cfg["type"] == "huggingface":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(cell_dir), use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(cell_dir))
        device = _select_device()
        model.to(device)
        model.eval()
        return ("hf", model, tokenizer)
    raise ValueError(f"unknown detector type: {detector_cfg['type']}")


def _score_tfidf(pipe, texts: list[str]) -> np.ndarray:
    return pipe.predict_proba(texts)[:, 1]


def _score_hf_chunked_both(model, tokenizer, texts: list[str],
                           window_size: int,
                           gpu_batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Chunk-then-aggregate scoring, returns (mean_pool, max_pool) in ONE pass.

    All chunks across all articles in the cell are flattened and forwarded
    in GPU batches of `gpu_batch`, then regrouped per article. This batches
    inference across articles (not one article at a time) and computes the
    mean-pool and max-pool aggregations from the same forward pass.
    """
    import torch
    from torch.nn import functional as F
    from src.detectors.chunking import tokenize_to_chunks

    device = _select_device()
    means = np.zeros(len(texts), dtype=np.float64)
    maxes = np.zeros(len(texts), dtype=np.float64)

    flat_chunks: list[dict] = []
    owners: list[int] = []
    for ai, txt in enumerate(texts):
        chunks = tokenize_to_chunks(txt, tokenizer, window_size, window_size)
        for c in chunks:
            flat_chunks.append(c)
            owners.append(ai)
    if not flat_chunks:
        return means, maxes

    per_article: list[list[float]] = [[] for _ in texts]
    for i in range(0, len(flat_chunks), gpu_batch):
        batch = flat_chunks[i:i + gpu_batch]
        owner_batch = owners[i:i + gpu_batch]
        input_ids = torch.stack([c["input_ids"] for c in batch]).to(device)
        attn = torch.stack([c["attention_mask"] for c in batch]).to(device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            probs = F.softmax(logits, dim=-1)
        for k, row in enumerate(probs):
            per_article[owner_batch[k]].append(float(row[1].item()))

    for ai, probs in enumerate(per_article):
        if probs:
            means[ai] = sum(probs) / len(probs)
            maxes[ai] = max(probs)
    return means, maxes


def _score_hf_native_long(model, tokenizer, texts: list[str],
                          max_length: int, batch_size: int) -> np.ndarray:
    import torch
    from torch.nn import functional as F
    device = _select_device()
    out = np.empty(len(texts), dtype=np.float64)
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            probs = F.softmax(logits, dim=-1)
        for j, p in enumerate(probs):
            out[i + j] = float(p[1].item())
    return out


# ---------------------------------------------------------------------------
# Metrics with bootstrap
# ---------------------------------------------------------------------------


def _f1_fake(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    p = tp / (tp + fp); r = tp / (tp + fn)
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def _pr_fake(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return p, r


def _bootstrap_ci(values_fn, *, y_true, scores, y_pred,
                  n_resamples: int = 1000, seed: int = 42,
                  alpha: float = 0.05) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = values_fn(y_true, scores, y_pred)
    samples = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        idx = rng.integers(0, n, n)
        samples[k] = values_fn(y_true[idx], scores[idx], y_pred[idx])
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def _metrics_with_ci(y_true: np.ndarray, scores: np.ndarray, y_pred: np.ndarray) -> dict:
    def _f1(yt, _s, yp): return _f1_fake(yt, yp)
    def _acc(yt, _s, yp): return _accuracy(yt, yp)
    def _au(yt, s, _yp): return _auroc(yt, s)
    def _prec(yt, _s, yp): return _pr_fake(yt, yp)[0]
    def _rec(yt, _s, yp): return _pr_fake(yt, yp)[1]

    f1, f1_lo, f1_hi = _bootstrap_ci(_f1, y_true=y_true, scores=scores, y_pred=y_pred)
    acc, acc_lo, acc_hi = _bootstrap_ci(_acc, y_true=y_true, scores=scores, y_pred=y_pred)
    au, au_lo, au_hi = _bootstrap_ci(_au, y_true=y_true, scores=scores, y_pred=y_pred)
    p, p_lo, p_hi = _bootstrap_ci(_prec, y_true=y_true, scores=scores, y_pred=y_pred)
    r, r_lo, r_hi = _bootstrap_ci(_rec, y_true=y_true, scores=scores, y_pred=y_pred)

    return {
        "n_total": int(len(y_true)),
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "fake_f1":     {"point": f1, "ci_lo": f1_lo, "ci_hi": f1_hi},
        "accuracy":    {"point": acc, "ci_lo": acc_lo, "ci_hi": acc_hi},
        "auroc":       {"point": au, "ci_lo": au_lo, "ci_hi": au_hi},
        "fake_precision": {"point": p, "ci_lo": p_lo, "ci_hi": p_hi},
        "fake_recall":    {"point": r, "ci_lo": r_lo, "ci_hi": r_hi},
    }


# ---------------------------------------------------------------------------
# Cell evaluation
# ---------------------------------------------------------------------------


def _evaluate_cell(*, cell: EvalCell, detector_kind: str, model_or_pipe,
                   tokenizer, detector_cfg: dict, chunking_cfg: dict,
                   out_dir: Path, symmetric: bool = False) -> dict:
    if symmetric:
        texts, labels, ids = _build_symmetric_eval_set(cell)
    else:
        texts, labels, ids = _build_eval_set(cell)
    if not texts:
        return {"status": "no_data", "cell_id": cell.cell_id, "eval_benchmark": cell.eval_benchmark}

    y_true = np.asarray(labels, dtype=np.int64)

    if detector_kind == "tfidf":
        scores_mean = _score_tfidf(model_or_pipe, texts)
        scores_max = scores_mean
    elif detector_cfg["type"] == "huggingface" and int(detector_cfg.get("max_length", 512)) >= 4096:
        scores_mean = _score_hf_native_long(
            model_or_pipe, tokenizer, texts,
            max_length=int(detector_cfg["max_length"]), batch_size=8,
        )
        scores_max = scores_mean
    else:
        window = int(chunking_cfg.get("window_size", 512))
        scores_mean, scores_max = _score_hf_chunked_both(
            model_or_pipe, tokenizer, texts, window_size=window, gpu_batch=32)

    y_pred_mean = (scores_mean >= 0.5).astype(np.int64)
    y_pred_max = (scores_max >= 0.5).astype(np.int64)

    metrics_mean = _metrics_with_ci(y_true, scores_mean, y_pred_mean)
    metrics_max = _metrics_with_ci(y_true, scores_max, y_pred_max)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "a", encoding="utf-8") as f:
        for _id, lab, sm, sx in zip(ids, labels, scores_mean, scores_max):
            f.write(json.dumps({
                "id": _id, "true_label": int(lab),
                "score_mean": float(sm), "score_max": float(sx),
                "pred_mean": int(sm >= 0.5), "pred_max": int(sx >= 0.5),
                "eval_cell": cell.cell_id,
                "eval_benchmark": cell.eval_benchmark,
            }) + "\n")

    return {
        "status": "ok",
        "cell_id": cell.cell_id,
        "eval_benchmark": cell.eval_benchmark,
        "metrics_mean_pool": metrics_mean,
        "metrics_max_pool": metrics_max,
    }


def _trained_cell_dir(benchmark: str, arch: str, seed: int) -> Path:
    return REPO_ROOT / "data" / "detectors" / benchmark / arch / f"seed{seed}"


def _eval_out_dir(trained_on: str, arch: str, seed: int, eval_on: str,
                  mode: str = "standard") -> Path:
    root = "eval_symmetric" if mode == "symmetric" else "eval"
    return REPO_ROOT / "results" / root / trained_on / arch / f"seed{seed}" / eval_on


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--detectors", nargs="+", default=None)
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="Trained-on benchmarks. Default: all in datasets.yaml.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--skip-transfer", action="store_true",
                        help="Skip cross-benchmark transfer eval cells.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Re-evaluate cells even if results.json exists.")
    parser.add_argument("--mode", choices=["standard", "symmetric"], default="standard",
                        help="standard: HR vs preserved-AF (Phase 1). "
                             "symmetric: laundered-AR vs preserved-AF (Phase 2 control) "
                             "-> results/eval_symmetric/. Same-benchmark only.")
    args = parser.parse_args()
    symmetric = args.mode == "symmetric"

    models_cfg = _load_yaml("models.yaml")
    datasets_cfg = _load_yaml("datasets.yaml")
    detectors_cfg = models_cfg["detectors"]
    chunking_cfg = models_cfg["chunking"]
    training_cfg = models_cfg["training"]

    detector_keys = args.detectors or list(detectors_cfg.keys())
    bench_keys = args.benchmarks or list(datasets_cfg["datasets"].keys())
    seeds = args.seeds or list(training_cfg["seeds"])

    print("=" * 72)
    print(f"T14 detector evaluation (v5)  mode={args.mode}")
    print("=" * 72)
    print(f"  detectors  : {detector_keys}")
    print(f"  trained_on : {bench_keys}")
    if symmetric:
        print(f"  eval       : laundered-AR vs preserved-AF (same-benchmark only)")
        print(f"  output     : results/eval_symmetric/")
    else:
        print(f"  eval_on    : {bench_keys}  (cross-benchmark transfer: {not args.skip_transfer})")
    print(f"  seeds      : {seeds}")
    print(f"  device     : {_select_device()}")
    print()

    done = errored = 0
    t_global = time.monotonic()

    for arch_key in detector_keys:
        det_cfg = detectors_cfg[arch_key]
        for trained_on in bench_keys:
            for seed in seeds:
                cell_dir = _trained_cell_dir(trained_on, arch_key, seed)
                if not (cell_dir / "DONE").exists():
                    print(f"  [SKIP] no trained model at {cell_dir.relative_to(REPO_ROOT)}")
                    continue

                tag = f"{arch_key}/{trained_on}/seed{seed}"
                print(f"\n----- {tag} -----")
                detector_kind = None
                model_or_pipe = tokenizer = None
                try:
                    detector_kind, model_or_pipe, tokenizer = _load_detector(
                        arch_key, cell_dir, det_cfg
                    )
                except Exception as exc:
                    errored += 1
                    print(f"  load failed: {type(exc).__name__}: {exc}")
                    continue

                try:
                    for eval_on in bench_keys:
                        if symmetric and eval_on != trained_on:
                            continue  # symmetric mode: same-benchmark only
                        if eval_on != trained_on and args.skip_transfer:
                            continue
                        if symmetric:
                            cells = _enumerate_symmetric_cells(eval_on)
                        elif eval_on == trained_on:
                            cells = _enumerate_same_bench_cells(eval_on)
                        else:
                            cells = _enumerate_transfer_cells(eval_on)

                        out_dir = _eval_out_dir(trained_on, arch_key, seed, eval_on, args.mode)
                        results_path = out_dir / "results.json"
                        if results_path.exists() and not args.no_resume:
                            print(f"  [{eval_on}] skipped (results.json present)")
                            continue

                        preds_path = out_dir / "predictions.jsonl"
                        if preds_path.exists():
                            preds_path.unlink()

                        cell_results = []
                        for ec in cells:
                            res = _evaluate_cell(
                                cell=ec,
                                detector_kind=detector_kind,
                                model_or_pipe=model_or_pipe,
                                tokenizer=tokenizer,
                                detector_cfg=det_cfg,
                                chunking_cfg=chunking_cfg,
                                out_dir=out_dir,
                                symmetric=symmetric,
                            )
                            cell_results.append(res)
                            if res["status"] == "ok":
                                done += 1
                                mf1 = res["metrics_mean_pool"]["fake_f1"]["point"]
                                print(f"    [{eval_on}/{ec.cell_id}] f1_mean={mf1:.3f}"
                                      f"  n={res['metrics_mean_pool']['n_total']}")

                        summary = {
                            "trained_on": trained_on,
                            "arch": arch_key,
                            "seed": seed,
                            "eval_on": eval_on,
                            "cells": cell_results,
                            "completed_at": _utc_now(),
                        }
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with open(results_path, "w", encoding="utf-8") as f:
                            json.dump(summary, f, indent=2, default=str)

                except Exception as exc:
                    errored += 1
                    print(f"  eval failed: {type(exc).__name__}: {exc}")
                    import traceback
                    traceback.print_exc()
                finally:
                    try:
                        import torch
                        if detector_kind == "hf":
                            del model_or_pipe
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

    wall = time.monotonic() - t_global
    print("\n" + "=" * 72)
    print(f"T14 SUMMARY  cells_evaluated={done}  errored={errored}  wall={wall:.1f}s")
    print("=" * 72)
    return 0 if errored == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
