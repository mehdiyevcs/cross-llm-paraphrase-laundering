"""T13: detector fine-tuning, v5 (105 cells = 7 archs x 3 benchmarks x 5 seeds).

For each (detector, benchmark, seed) cell, loads the pre-built train/val/test
splits from `data/sources/{benchmark}/splits/{train,val,test}.jsonl`, fine-tunes
the detector, and writes the resulting model + training_config.json +
training_log.json + a DONE sentinel to
`data/detectors/{benchmark}/{arch}/seed{n}/`.

The S0 regime (per pre-reg sec. 9) trains on HR + HF only (no AI text in the
training pool). All scaffolding for adversarial-training defence baselines
(pre-reg sec. 10.1) is supported via a separate script; this script never
mixes AF into the training set.

Resumability
------------
A DONE sentinel file at `data/detectors/{benchmark}/{arch}/seed{n}/DONE`
marks a cell as complete. On re-run the cell is skipped unless --no-resume
is passed. Partial cells (no DONE sentinel) are restarted from scratch;
within-epoch resume is intentionally not supported because Colab disconnects
typically lose ~minutes, not ~hours.

Inputs
------
  data/sources/{benchmark}/splits/train.jsonl  (1400 records: 700 HR + 700 HF)
  data/sources/{benchmark}/splits/val.jsonl    (200 records: 100 HR + 100 HF)
  data/sources/{benchmark}/splits/test.jsonl   (400 records: 200 HR + 200 HF)
  configs/models.yaml::detectors  (7 architectures + max_length)
  configs/models.yaml::training   (lr, warmup, optimiser, seeds, batch sizes)
  configs/models.yaml::chunking   (mean_pool window=512 stride=512)

Outputs
-------
  data/detectors/{benchmark}/{arch}/seed{n}/
    - pytorch_model.bin (or model.safetensors) + tokenizer files       (HF)
    - tfidf_pipeline.joblib                                            (TF-IDF)
    - training_config.json   {arch, benchmark, seed, hyperparams, hardware fp}
    - training_log.json      {per-epoch metrics, best epoch, wall time}
    - DONE                   sentinel marking the cell as complete

Usage
-----
    python scripts/60_train_detectors.py
        # train all 105 cells, skipping completed ones

    python scripts/60_train_detectors.py --detectors distilbert --benchmarks welfake
        # train one detector x one benchmark x 5 seeds (5 cells)

    python scripts/60_train_detectors.py --seeds 42
        # only the seed=42 row (21 cells)

    python scripts/60_train_detectors.py --no-resume
        # re-train every cell from scratch (rare; for ablation)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Config and IO
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------


def _select_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _hardware_fingerprint() -> dict[str, Any]:
    import platform
    fp = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": _select_device(),
    }
    try:
        import torch
        fp["torch"] = torch.__version__
        if torch.cuda.is_available():
            fp["cuda_device"] = torch.cuda.get_device_name(0)
            fp["cuda_capability"] = torch.cuda.get_device_capability(0)
    except Exception:
        pass
    return fp


def _supports_bf16(device: str) -> bool:
    try:
        import torch
        if device != "cuda":
            return False
        cap = torch.cuda.get_device_capability(0)
        # Ampere (8.x) and newer support bf16 natively.
        return cap[0] >= 8
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Cell-level paths
# ---------------------------------------------------------------------------


def _cell_dir(benchmark: str, arch: str, seed: int) -> Path:
    return REPO_ROOT / "data" / "detectors" / benchmark / arch / f"seed{seed}"


def _is_done(cell_dir: Path) -> bool:
    return (cell_dir / "DONE").exists()


def _mark_done(cell_dir: Path) -> None:
    (cell_dir / "DONE").write_text(_utc_now() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@dataclass
class SplitData:
    texts: list[str]
    labels: list[int]
    ids: list[str]


def _concat_title_body(rec: dict) -> str:
    title = (rec.get("title") or "").strip()
    body = (rec.get("text") or "").strip()
    if title and body:
        return f"{title}\n\n{body}"
    return body or title


def _load_split(benchmark: str, split: str) -> SplitData:
    path = REPO_ROOT / "data" / "sources" / benchmark / "splits" / f"{split}.jsonl"
    recs = _load_jsonl(path)
    texts = [_concat_title_body(r) for r in recs]
    labels = [int(r["label"]) for r in recs]
    ids = [str(r["id"]) for r in recs]
    return SplitData(texts=texts, labels=labels, ids=ids)


# ---------------------------------------------------------------------------
# TF-IDF training
# ---------------------------------------------------------------------------


def _train_tfidf(
    *,
    benchmark: str,
    seed: int,
    cell_dir: Path,
    detector_cfg: dict,
    training_cfg: dict,
) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import f1_score, accuracy_score
    import joblib

    train = _load_split(benchmark, "train")
    val = _load_split(benchmark, "val")

    t0 = time.monotonic()
    vec = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    clf = LogisticRegression(
        solver="liblinear",
        C=1.0,
        max_iter=2000,
        random_state=seed,
    )
    pipe = Pipeline([("tfidf", vec), ("logreg", clf)])
    pipe.fit(train.texts, train.labels)

    val_pred = pipe.predict(val.texts)
    val_f1 = f1_score(val.labels, val_pred, pos_label=1, zero_division=0)
    val_acc = accuracy_score(val.labels, val_pred)

    cell_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, cell_dir / "tfidf_pipeline.joblib")

    wall_s = time.monotonic() - t0
    return {
        "epochs_run": 1,
        "wall_seconds": wall_s,
        "val_fake_f1_per_epoch": [val_f1],
        "val_accuracy_per_epoch": [val_acc],
        "best_epoch": 1,
        "best_val_fake_f1": val_f1,
    }


# ---------------------------------------------------------------------------
# HuggingFace training
# ---------------------------------------------------------------------------


def _build_hf_dataset(split: SplitData, tokenizer, max_length: int):
    """Encode a split with the given tokenizer; truncates to max_length.

    For train/val we truncate; at eval time the chunking module reads the
    untruncated text directly. Mirrors v5 chunk-then-aggregate design:
    train at single-window precision, evaluate over the full article.
    """
    from datasets import Dataset

    def _gen():
        for txt, lab, _id in zip(split.texts, split.labels, split.ids):
            yield {"text": txt, "labels": lab, "id": _id}

    ds = Dataset.from_generator(_gen)

    def _tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    ds = ds.map(_tok, batched=True, remove_columns=["text", "id"])
    return ds


def _train_hf(
    *,
    benchmark: str,
    arch_key: str,
    seed: int,
    cell_dir: Path,
    detector_cfg: dict,
    training_cfg: dict,
) -> dict:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        EarlyStoppingCallback,
        set_seed as hf_set_seed,
    )
    from sklearn.metrics import f1_score, accuracy_score

    hf_set_seed(seed)

    model_id = detector_cfg["spec"]
    max_length = int(detector_cfg["max_length"])
    is_large = "large" in arch_key or "longformer" in arch_key
    is_longformer = "longformer" in arch_key

    lr = float(training_cfg["lr_large"]) if is_large else float(training_cfg["lr_base"])
    # Longformer-large runs at max_length=4096; a batch of 8 such sequences
    # OOMs on long-article benchmarks (welfake/gossipcop). Use a small
    # per-device batch with gradient accumulation to keep the effective
    # batch size at 8 while quartering peak memory.
    if is_longformer:
        bs = 2
        grad_accum = 4
    elif is_large:
        bs = int(training_cfg["batch_size_large"])
        grad_accum = 1
    else:
        bs = int(training_cfg["batch_size_base"])
        grad_accum = 1
    epochs = int(training_cfg["epochs"])
    warmup_ratio = float(training_cfg["warmup_ratio"])
    grad_clip = float(training_cfg["grad_clip"])
    weight_decay = float(training_cfg["weight_decay"])
    adam_eps = float(training_cfg["adam_epsilon"])
    patience = int(training_cfg["early_stopping"]["patience"]) if training_cfg["early_stopping"]["enabled"] else None

    device = _select_device()
    use_bf16 = (training_cfg["precision"] == "bf16") and _supports_bf16(device)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    train_split = _load_split(benchmark, "train")
    val_split = _load_split(benchmark, "val")

    train_ds = _build_hf_dataset(train_split, tokenizer, max_length=max_length)
    val_ds = _build_hf_dataset(val_split, tokenizer, max_length=max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=2,
    )

    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "fake_f1": f1_score(labels, preds, pos_label=1, zero_division=0),
            "accuracy": accuracy_score(labels, preds),
        }

    # TrainingArguments / Trainer kwargs drift across transformers versions
    # (e.g. evaluation_strategy -> eval_strategy, tokenizer -> processing_class,
    # overwrite_output_dir removed). Build defensively: only pass kwargs the
    # installed version's signature actually accepts.
    import inspect
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)

    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(cell_dir / "_hf_tmp"),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": bs,
        "per_device_eval_batch_size": bs * 2,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "adam_epsilon": adam_eps,
        "warmup_ratio": warmup_ratio,
        "max_grad_norm": grad_clip,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "fake_f1",
        "greater_is_better": True,
        "bf16": use_bf16,
        "fp16": False,
        "seed": seed,
        "data_seed": seed,
        "report_to": [],
        "logging_steps": 20,
        "gradient_accumulation_steps": grad_accum,
        "overwrite_output_dir": True,
    }
    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_params}
    args = TrainingArguments(**ta_kwargs)

    callbacks = []
    if patience is not None:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    collator = DataCollatorWithPadding(tokenizer)

    trainer_params = set(inspect.signature(Trainer.__init__).parameters)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": collator,
        "compute_metrics": _compute_metrics,
        "callbacks": callbacks,
    }
    # tokenizer arg was renamed to processing_class in recent transformers.
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    t0 = time.monotonic()
    trainer.train()
    wall_s = time.monotonic() - t0

    cell_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(cell_dir))
    tokenizer.save_pretrained(str(cell_dir))

    import shutil
    tmp = cell_dir / "_hf_tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)

    val_fake_f1_per_epoch = [
        m["eval_fake_f1"] for m in trainer.state.log_history if "eval_fake_f1" in m
    ]
    val_accuracy_per_epoch = [
        m["eval_accuracy"] for m in trainer.state.log_history if "eval_accuracy" in m
    ]
    best_epoch = int(np.argmax(val_fake_f1_per_epoch)) + 1 if val_fake_f1_per_epoch else 0
    best_val_fake_f1 = max(val_fake_f1_per_epoch) if val_fake_f1_per_epoch else 0.0

    return {
        "epochs_run": len(val_fake_f1_per_epoch),
        "wall_seconds": wall_s,
        "val_fake_f1_per_epoch": val_fake_f1_per_epoch,
        "val_accuracy_per_epoch": val_accuracy_per_epoch,
        "best_epoch": best_epoch,
        "best_val_fake_f1": best_val_fake_f1,
    }


# ---------------------------------------------------------------------------
# Cell driver
# ---------------------------------------------------------------------------


def _run_cell(
    *,
    benchmark: str,
    arch_key: str,
    seed: int,
    detector_cfg: dict,
    training_cfg: dict,
    resume: bool,
) -> dict:
    cell_dir = _cell_dir(benchmark, arch_key, seed)
    if resume and _is_done(cell_dir):
        return {"status": "skipped_done", "cell_dir": str(cell_dir)}

    cell_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(seed)

    if detector_cfg["type"] == "classical":
        log = _train_tfidf(
            benchmark=benchmark,
            seed=seed,
            cell_dir=cell_dir,
            detector_cfg=detector_cfg,
            training_cfg=training_cfg,
        )
    elif detector_cfg["type"] == "huggingface":
        log = _train_hf(
            benchmark=benchmark,
            arch_key=arch_key,
            seed=seed,
            cell_dir=cell_dir,
            detector_cfg=detector_cfg,
            training_cfg=training_cfg,
        )
    else:
        raise ValueError(f"unknown detector type: {detector_cfg['type']}")

    training_config = {
        "arch": arch_key,
        "benchmark": benchmark,
        "seed": seed,
        "detector": detector_cfg,
        "training": training_cfg,
        "hardware": _hardware_fingerprint(),
        "completed_at": _utc_now(),
    }
    (cell_dir / "training_config.json").write_text(
        json.dumps(training_config, indent=2, default=str), encoding="utf-8"
    )
    (cell_dir / "training_log.json").write_text(
        json.dumps(log, indent=2, default=str), encoding="utf-8"
    )
    _mark_done(cell_dir)
    return {"status": "trained", "cell_dir": str(cell_dir), **log}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--detectors", nargs="+", default=None,
                        help="Detector keys from models.yaml::detectors. Default: all 7.")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="Benchmark keys. Default: welfake gossipcop ifnd.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Training seeds. Default: 13 21 42 87 144.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Re-train every cell even if DONE sentinel exists.")
    args = parser.parse_args()

    models_cfg = _load_yaml("models.yaml")
    datasets_cfg = _load_yaml("datasets.yaml")
    detectors_cfg = models_cfg["detectors"]
    training_cfg = models_cfg["training"]

    detector_keys = args.detectors or list(detectors_cfg.keys())
    bad = [d for d in detector_keys if d not in detectors_cfg]
    if bad:
        print(f"Unknown detectors: {bad}. Available: {list(detectors_cfg)}", file=sys.stderr)
        return 2

    bench_keys = args.benchmarks or list(datasets_cfg["datasets"].keys())
    bad = [b for b in bench_keys if b not in datasets_cfg["datasets"]]
    if bad:
        print(f"Unknown benchmarks: {bad}. Available: {list(datasets_cfg['datasets'])}", file=sys.stderr)
        return 2

    seeds = args.seeds or list(training_cfg["seeds"])

    print("=" * 72)
    print("T13 detector training (v5)")
    print("=" * 72)
    print(f"  detectors  : {detector_keys}")
    print(f"  benchmarks : {bench_keys}")
    print(f"  seeds      : {seeds}")
    print(f"  resume     : {not args.no_resume}")
    print(f"  device     : {_select_device()}")
    print(f"  bf16 ok    : {_supports_bf16(_select_device())}")
    print()

    total = len(detector_keys) * len(bench_keys) * len(seeds)
    done = skipped = errored = 0
    t_global = time.monotonic()

    for arch_key in detector_keys:
        det_cfg = detectors_cfg[arch_key]
        for bench in bench_keys:
            for seed in seeds:
                tag = f"{arch_key}/{bench}/seed{seed}"
                print(f"\n----- {tag} -----")
                t_cell = time.monotonic()
                try:
                    res = _run_cell(
                        benchmark=bench,
                        arch_key=arch_key,
                        seed=seed,
                        detector_cfg=det_cfg,
                        training_cfg=training_cfg,
                        resume=not args.no_resume,
                    )
                    if res["status"] == "skipped_done":
                        skipped += 1
                        print(f"  [{tag}] skipped (DONE sentinel present)")
                    else:
                        done += 1
                        elapsed = time.monotonic() - t_cell
                        print(f"  [{tag}] trained ok  best_val_fake_f1={res.get('best_val_fake_f1', 0):.4f}"
                              f"  wall={elapsed:.1f}s")
                except Exception as exc:
                    errored += 1
                    print(f"  [{tag}] ERROR: {type(exc).__name__}: {exc}")
                    import traceback
                    traceback.print_exc()

                processed = done + skipped + errored
                wall = time.monotonic() - t_global
                rate = processed / wall if wall > 0 else 0
                eta_s = (total - processed) / rate if rate > 0 else 0
                print(f"  global: {processed}/{total}  rate={rate*60:.2f} cells/min"
                      f"  ETA={int(eta_s//60)}m {int(eta_s%60)}s")

    print("\n" + "=" * 72)
    print(f"T13 SUMMARY  trained={done}  skipped={skipped}  errored={errored}  total={total}")
    print("=" * 72)
    return 0 if errored == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
