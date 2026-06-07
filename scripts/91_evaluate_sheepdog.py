"""Evaluate the SheepDog publisher-restyle attack against trained RoBERTa-large.

Companion to 90_sheepdog_attack.py. For each (benchmark, seed) trained
RoBERTa-large checkpoint (from T13), scores the restyled test set produced
by 90_sheepdog_attack.py and computes attacked AUROC / F1 (chunk-then-mean
aggregation, matching 70_evaluate.py). Writes per-seed predictions and a
benchmark-level summary.

Designed to run on Colab, where the trained checkpoints live in
data/detectors/{benchmark}/roberta_large/seed{n}/. Locally it will skip
benchmarks whose checkpoints are missing.

Inputs
------
  data/detectors/{benchmark}/roberta_large/seed{n}/    (T13 trained models)
  results/sheepdog_attack/{benchmark}/restyled.jsonl   (from 90_sheepdog_attack.py)

Outputs
-------
  results/eval_sheepdog/{benchmark}/roberta_large/seed{n}/predictions.jsonl
  results/eval_sheepdog/{benchmark}/roberta_large/seed{n}/results.json
  results/eval_sheepdog/{benchmark}/roberta_large/summary.json

Usage
-----
    python scripts/91_evaluate_sheepdog.py
        # default: both benchmarks, all seeds present
    python scripts/91_evaluate_sheepdog.py --benchmarks gossipcop --seeds 42
        # subset
    python scripts/91_evaluate_sheepdog.py --no-resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _select_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Detector load + score (mirrors 70_evaluate.py)
# ---------------------------------------------------------------------------


def _load_hf_detector(cell_dir: Path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(cell_dir), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(cell_dir))
    device = _select_device()
    model.to(device)
    model.eval()
    return model, tokenizer


def _score_chunked(model, tokenizer, texts: list[str], window_size: int,
                   gpu_batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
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


# ---------------------------------------------------------------------------
# Metrics (same definitions as 70_evaluate.py, with bootstrap CI)
# ---------------------------------------------------------------------------


def _f1_fake(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    p = tp / (tp + fp); r = tp / (tp + fn)
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def _accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def _auroc(y_true, scores):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def _bootstrap_ci(point_fn, *, y_true, scores, y_pred,
                  n_resamples=1000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = point_fn(y_true, scores, y_pred)
    samples = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        idx = rng.integers(0, n, n)
        samples[k] = point_fn(y_true[idx], scores[idx], y_pred[idx])
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def _metrics_with_ci(y_true, scores, y_pred):
    def _f1(yt, _s, yp): return _f1_fake(yt, yp)
    def _acc(yt, _s, yp): return _accuracy(yt, yp)
    def _au(yt, s, _yp): return _auroc(yt, s)
    f1, f1_lo, f1_hi = _bootstrap_ci(_f1, y_true=y_true, scores=scores, y_pred=y_pred)
    acc, acc_lo, acc_hi = _bootstrap_ci(_acc, y_true=y_true, scores=scores, y_pred=y_pred)
    au, au_lo, au_hi = _bootstrap_ci(_au, y_true=y_true, scores=scores, y_pred=y_pred)
    return {
        "n_total": int(len(y_true)),
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "fake_f1":  {"point": f1,  "ci_lo": f1_lo,  "ci_hi": f1_hi},
        "accuracy": {"point": acc, "ci_lo": acc_lo, "ci_hi": acc_hi},
        "auroc":    {"point": au,  "ci_lo": au_lo,  "ci_hi": au_hi},
    }


# ---------------------------------------------------------------------------
# Per-(benchmark, seed) eval
# ---------------------------------------------------------------------------


def _restyled_path(benchmark: str) -> Path:
    return REPO_ROOT / "results" / "sheepdog_attack" / benchmark / "restyled.jsonl"


def _trained_cell_dir(benchmark: str, arch: str, seed: int) -> Path:
    return REPO_ROOT / "data" / "detectors" / benchmark / arch / f"seed{seed}"


def _out_dir(benchmark: str, arch: str, seed: int) -> Path:
    return (
        REPO_ROOT / "results" / "eval_sheepdog"
        / benchmark / arch / f"seed{seed}"
    )


def evaluate_cell(benchmark: str, seed: int, window: int,
                  no_resume: bool) -> dict | None:
    cell_dir = _trained_cell_dir(benchmark, "roberta_large", seed)
    if not (cell_dir / "DONE").exists():
        print(f"  [SKIP] no trained model at {cell_dir.relative_to(REPO_ROOT)}",
              file=sys.stderr, flush=True)
        return None

    restyled_path = _restyled_path(benchmark)
    if not restyled_path.exists():
        raise FileNotFoundError(
            f"missing {restyled_path}; run 90_sheepdog_attack.py first"
        )

    out_dir = _out_dir(benchmark, "roberta_large", seed)
    results_path = out_dir / "results.json"
    if results_path.exists() and not no_resume:
        with open(results_path) as f:
            return json.load(f)

    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"
    if preds_path.exists():
        preds_path.unlink()

    rows = _load_jsonl(restyled_path)
    texts = [r["text"] for r in rows]
    labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    ids = [r["id"] for r in rows]

    t0 = time.monotonic()
    model, tokenizer = _load_hf_detector(cell_dir)
    scores_mean, scores_max = _score_chunked(model, tokenizer, texts,
                                             window_size=window, gpu_batch=32)
    dt = time.monotonic() - t0

    y_pred_mean = (scores_mean >= 0.5).astype(np.int64)
    y_pred_max = (scores_max >= 0.5).astype(np.int64)
    metrics_mean = _metrics_with_ci(labels, scores_mean, y_pred_mean)
    metrics_max = _metrics_with_ci(labels, scores_max, y_pred_max)

    with open(preds_path, "w", encoding="utf-8") as f:
        for _id, lab, sm, sx in zip(ids, labels, scores_mean, scores_max):
            f.write(json.dumps({
                "id": _id,
                "true_label": int(lab),
                "score_mean": float(sm),
                "score_max": float(sx),
                "pred_mean": int(sm >= 0.5),
                "pred_max": int(sx >= 0.5),
            }) + "\n")

    payload = {
        "benchmark": benchmark,
        "arch": "roberta_large",
        "seed": seed,
        "n": int(len(labels)),
        "elapsed_seconds": round(dt, 2),
        "metrics_mean_pool": metrics_mean,
        "metrics_max_pool": metrics_max,
    }
    with open(results_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    # Free GPU memory before the next cell
    del model
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return payload


def aggregate(benchmark: str, per_seed: list[dict]) -> dict:
    if not per_seed:
        return {"benchmark": benchmark, "arch": "roberta_large", "n_seeds": 0}
    aurocs = [r["metrics_mean_pool"]["auroc"]["point"] for r in per_seed]
    f1s = [r["metrics_mean_pool"]["fake_f1"]["point"] for r in per_seed]
    accs = [r["metrics_mean_pool"]["accuracy"]["point"] for r in per_seed]
    return {
        "benchmark": benchmark,
        "arch": "roberta_large",
        "n_seeds": len(per_seed),
        "auroc_mean": float(np.mean(aurocs)),
        "auroc_std": float(np.std(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
        "fake_f1_mean": float(np.mean(f1s)),
        "fake_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--benchmarks", nargs="+",
                        default=["welfake", "gossipcop"],
                        choices=["welfake", "gossipcop", "ifnd"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="If omitted, evaluates every seed with a DONE sentinel.")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    models_cfg = _load_yaml("models.yaml")
    chunking_cfg = models_cfg["chunking"]
    training_cfg = models_cfg["training"]
    window = int(chunking_cfg.get("window_size", 512))
    seeds = args.seeds or list(training_cfg["seeds"])

    print("=" * 72)
    print("SheepDog-attack evaluation (RoBERTa-large)")
    print("=" * 72)
    print(f"  benchmarks : {args.benchmarks}")
    print(f"  seeds      : {seeds}")
    print(f"  window     : {window}")
    print(f"  device     : {_select_device()}")
    print()

    for benchmark in args.benchmarks:
        per_seed: list[dict] = []
        for seed in seeds:
            tag = f"roberta_large/{benchmark}/seed{seed}"
            print(f"----- {tag} -----")
            try:
                res = evaluate_cell(benchmark, seed, window, args.no_resume)
            except FileNotFoundError as e:
                print(f"  ABORT {benchmark}: {e}", file=sys.stderr)
                break
            except Exception as e:
                print(f"  ERROR {tag}: {type(e).__name__}: {e}",
                      file=sys.stderr)
                continue
            if res is not None:
                au = res["metrics_mean_pool"]["auroc"]["point"]
                f1 = res["metrics_mean_pool"]["fake_f1"]["point"]
                acc = res["metrics_mean_pool"]["accuracy"]["point"]
                print(f"  AUROC={au:.4f}  F1={f1:.4f}  Acc={acc:.4f}  "
                      f"n={res['n']}  {res['elapsed_seconds']}s")
                per_seed.append(res)

        summary = aggregate(benchmark, per_seed)
        summary_path = (
            REPO_ROOT / "results" / "eval_sheepdog"
            / benchmark / "roberta_large" / "summary.json"
        )
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        print(f"  -> {summary_path.relative_to(REPO_ROOT)}")
        if per_seed:
            print(f"  MEAN  AUROC={summary['auroc_mean']:.4f}  "
                  f"F1={summary['fake_f1_mean']:.4f}  "
                  f"Acc={summary['accuracy_mean']:.4f}  "
                  f"(over {summary['n_seeds']} seeds)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
