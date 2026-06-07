"""Adversarial-training control (referee response): train detectors in the
register-matched space, then test on the unchanged Phase 2 protocol.

Where 60_train_detectors.py trains on human text only (S0 regime: HR real vs HF
fake), this script trains on the LAUNDERED, register-matched space:
  real  class (label 0) = laundered-AR from the TRAIN split  (ar_train source)
  fake  class (label 1) = preserved-AF restricted to TRAIN claim ids
Both classes are pooled over the same cells the Phase 2 eval uses
(chains cf/pm/wf x rounds 2/3; AF over v0 sources anchor/gpt/gemini), balanced
50/50, with an internal train/val split carved by claim id (no claim in both).

The question this answers: once a detector is trained where register no longer
separates the classes, can it recover veracity discrimination? Recovery means
the S0 collapse was a training-distribution shortcut; no recovery means the
benchmark carries little veracity signal for this detector to learn.

LEAKAGE GUARANTEE
-----------------
train.jsonl and test.jsonl are disjoint by id (verified). ar_train is generated
only from train reals; AF here is filtered to train fake claim ids. So no article
used to train an adversarial detector appears in the Phase 2 TEST set evaluated
by 72_evaluate_adversarial.py (which restricts both classes to test claim ids).

Inputs
------
  data/laundered/v1_minimal/ar_train/{bench}/{chain}/r{round}/launder.jsonl
  data/preserved/v1_minimal/{v0}/{bench}/{chain}/r{round}/preserved.jsonl
  data/sources/{bench}/splits/train.jsonl   (to resolve train fake claim ids)
  configs/models.yaml::detectors, ::training

Outputs (mirror 60, separate tree so S0 checkpoints are never clobbered)
------------------------------------------------------------------------
  data/detectors_adv/{bench}/{arch}/seed{n}/
    - model + tokenizer
    - training_config.json, training_log.json, adv_dataset_manifest.json, DONE

Usage
-----
    python scripts/61_train_adversarial.py                       # roberta_large x 3 bench x 5 seeds
    python scripts/61_train_adversarial.py --benchmarks welfake --seeds 42   # smoke
    python scripts/61_train_adversarial.py --no-resume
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

CHAINS = ("cf", "pm", "wf")
ROUNDS = (2, 3)
AF_V0_SOURCES = ("anchor", "gpt", "gemini")
VAL_FRACTION = 0.10
BALANCE_SEED = 42


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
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


def _supports_bf16(device: str) -> bool:
    try:
        import torch
        if device != "cuda":
            return False
        return torch.cuda.get_device_capability(0)[0] >= 8
    except Exception:
        return False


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


def _hardware_fingerprint() -> dict[str, Any]:
    import platform
    fp = {"python": platform.python_version(), "platform": platform.platform(),
          "device": _select_device()}
    try:
        import torch
        fp["torch"] = torch.__version__
        if torch.cuda.is_available():
            fp["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return fp


def _concat_title_body(rec: dict) -> str:
    title = (rec.get("title") or "").strip()
    body = (rec.get("text") or rec.get("body") or "").strip()
    if title and body:
        return f"{title}\n\n{body}"
    return body or title


def _cell_dir(benchmark: str, arch: str, seed: int) -> Path:
    return REPO_ROOT / "data" / "detectors_adv" / benchmark / arch / f"seed{seed}"


# ---------------------------------------------------------------------------
# Register-matched dataset construction (train split, leak-free)
# ---------------------------------------------------------------------------


@dataclass
class Pool:
    texts: list[str]
    labels: list[int]
    claims: list[str]


def _train_fake_claim_ids(benchmark: str) -> set[str]:
    path = REPO_ROOT / "data" / "sources" / benchmark / "splits" / "train.jsonl"
    return {str(r["id"]) for r in _load_jsonl(path) if int(r["label"]) == 1}


def _build_adv_pool(benchmark: str) -> Pool:
    """Real = laundered ar_train; Fake = preserved-AF filtered to train claim ids.
    Pooled over CHAINS x ROUNDS (and AF over v0 sources)."""
    train_fake = _train_fake_claim_ids(benchmark)

    real_texts: list[str] = []
    real_claims: list[str] = []
    for chain in CHAINS:
        for r in ROUNDS:
            p = (REPO_ROOT / "data" / "laundered" / "v1_minimal" / "ar_train" /
                 benchmark / chain / f"r{r}" / "launder.jsonl")
            for rec in _load_jsonl(p):
                if rec.get("status") != "accepted":
                    continue
                real_texts.append(_concat_title_body(rec))
                real_claims.append(str(rec.get("claim_id", "")))

    fake_texts: list[str] = []
    fake_claims: list[str] = []
    for v0 in AF_V0_SOURCES:
        for chain in CHAINS:
            for r in ROUNDS:
                p = (REPO_ROOT / "data" / "preserved" / "v1_minimal" / v0 /
                     benchmark / chain / f"r{r}" / "preserved.jsonl")
                for rec in _load_jsonl(p):
                    cid = str(rec.get("claim_id", ""))
                    if cid not in train_fake:   # keep only TRAIN-claim fakes (no leakage)
                        continue
                    fake_texts.append(_concat_title_body(rec))
                    fake_claims.append(cid)

    return Pool(
        texts=real_texts + fake_texts,
        labels=[0] * len(real_texts) + [1] * len(fake_texts),
        claims=real_claims + fake_claims,
    )


def _balance_and_split(pool: Pool, seed: int) -> tuple[list[str], list[int], list[str], list[int], dict]:
    """Balance classes 50/50 (downsample majority), then carve a claim-disjoint
    val split (VAL_FRACTION of claims). Returns train/val texts+labels + manifest."""
    rng = random.Random(BALANCE_SEED)
    idx_real = [i for i, l in enumerate(pool.labels) if l == 0]
    idx_fake = [i for i, l in enumerate(pool.labels) if l == 1]
    n = min(len(idx_real), len(idx_fake))
    idx_real = rng.sample(idx_real, n)
    idx_fake = rng.sample(idx_fake, n)
    keep = idx_real + idx_fake

    # claim-disjoint val: hold out VAL_FRACTION of distinct claims
    claims = sorted({pool.claims[i] for i in keep})
    rng.shuffle(claims)
    n_val_claims = max(1, int(len(claims) * VAL_FRACTION))
    val_claims = set(claims[:n_val_claims])

    tr_t, tr_l, va_t, va_l = [], [], [], []
    for i in keep:
        if pool.claims[i] in val_claims:
            va_t.append(pool.texts[i]); va_l.append(pool.labels[i])
        else:
            tr_t.append(pool.texts[i]); tr_l.append(pool.labels[i])

    manifest = {
        "n_real_available": len(idx_real), "n_fake_available": len(idx_fake),
        "balanced_per_class": n,
        "n_train": len(tr_t), "n_val": len(va_t),
        "n_val_claims": len(val_claims),
        "train_real": int(sum(1 for x in tr_l if x == 0)),
        "train_fake": int(sum(1 for x in tr_l if x == 1)),
        "val_real": int(sum(1 for x in va_l if x == 0)),
        "val_fake": int(sum(1 for x in va_l if x == 1)),
        "chains": list(CHAINS), "rounds": list(ROUNDS), "af_v0_sources": list(AF_V0_SOURCES),
    }
    return tr_t, tr_l, va_t, va_l, manifest


# ---------------------------------------------------------------------------
# Training (hyperparameters identical to 60_train_detectors.py::_train_hf)
# ---------------------------------------------------------------------------


def _train_hf_adv(*, arch_key: str, detector_cfg: dict, training_cfg: dict,
                  seed: int, cell_dir: Path,
                  tr_texts, tr_labels, va_texts, va_labels) -> dict:
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainingArguments, EarlyStoppingCallback, set_seed as hf_set_seed,
    )
    from datasets import Dataset
    from sklearn.metrics import f1_score, accuracy_score
    import inspect

    hf_set_seed(seed)
    model_id = detector_cfg["spec"]
    max_length = int(detector_cfg["max_length"])
    is_large = "large" in arch_key or "longformer" in arch_key
    is_longformer = "longformer" in arch_key
    lr = float(training_cfg["lr_large"]) if is_large else float(training_cfg["lr_base"])
    if is_longformer:
        bs, grad_accum = 2, 4
    elif is_large:
        bs, grad_accum = int(training_cfg["batch_size_large"]), 1
    else:
        bs, grad_accum = int(training_cfg["batch_size_base"]), 1
    epochs = int(training_cfg["epochs"])
    warmup_ratio = float(training_cfg["warmup_ratio"])
    grad_clip = float(training_cfg["grad_clip"])
    weight_decay = float(training_cfg["weight_decay"])
    adam_eps = float(training_cfg["adam_epsilon"])
    patience = (int(training_cfg["early_stopping"]["patience"])
                if training_cfg["early_stopping"]["enabled"] else None)

    device = _select_device()
    use_bf16 = (training_cfg["precision"] == "bf16") and _supports_bf16(device)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    def _ds(texts, labels):
        def _gen():
            for t, l in zip(texts, labels):
                yield {"text": t, "labels": l}
        d = Dataset.from_generator(_gen)
        return d.map(lambda b: tokenizer(b["text"], truncation=True,
                                         max_length=max_length, padding=False),
                     batched=True, remove_columns=["text"])

    train_ds, val_ds = _ds(tr_texts, tr_labels), _ds(va_texts, va_labels)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)

    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"fake_f1": f1_score(labels, preds, pos_label=1, zero_division=0),
                "accuracy": accuracy_score(labels, preds)}

    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(cell_dir / "_hf_tmp"),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": bs,
        "per_device_eval_batch_size": bs * 2,
        "learning_rate": lr, "weight_decay": weight_decay, "adam_epsilon": adam_eps,
        "warmup_ratio": warmup_ratio, "max_grad_norm": grad_clip,
        eval_key: "epoch", "save_strategy": "epoch", "save_total_limit": 1,
        "load_best_model_at_end": True, "metric_for_best_model": "fake_f1",
        "greater_is_better": True, "bf16": use_bf16, "fp16": False,
        "seed": seed, "data_seed": seed, "report_to": [], "logging_steps": 20,
        "gradient_accumulation_steps": grad_accum, "overwrite_output_dir": True,
    }
    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_params}
    args = TrainingArguments(**ta_kwargs)

    callbacks = [EarlyStoppingCallback(early_stopping_patience=patience)] if patience else []
    collator = DataCollatorWithPadding(tokenizer)
    trainer_params = set(inspect.signature(Trainer.__init__).parameters)
    tk: dict[str, Any] = {"model": model, "args": args, "train_dataset": train_ds,
                          "eval_dataset": val_ds, "data_collator": collator,
                          "compute_metrics": _compute_metrics, "callbacks": callbacks}
    if "processing_class" in trainer_params:
        tk["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        tk["tokenizer"] = tokenizer
    trainer = Trainer(**tk)

    t0 = time.monotonic()
    trainer.train()
    wall_s = time.monotonic() - t0

    cell_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(cell_dir))
    tokenizer.save_pretrained(str(cell_dir))
    import shutil
    shutil.rmtree(cell_dir / "_hf_tmp", ignore_errors=True)

    f1s = [m["eval_fake_f1"] for m in trainer.state.log_history if "eval_fake_f1" in m]
    accs = [m["eval_accuracy"] for m in trainer.state.log_history if "eval_accuracy" in m]
    return {
        "epochs_run": len(f1s), "wall_seconds": wall_s,
        "val_fake_f1_per_epoch": f1s, "val_accuracy_per_epoch": accs,
        "best_epoch": int(np.argmax(f1s)) + 1 if f1s else 0,
        "best_val_fake_f1": max(f1s) if f1s else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--detectors", nargs="+", default=["roberta_large"],
                        help="Detector keys from models.yaml. Default: roberta_large.")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="Default: all in datasets.yaml.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Default: models.yaml::training.seeds.")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    models_cfg = _load_yaml("models.yaml")
    datasets_cfg = _load_yaml("datasets.yaml")
    detectors_cfg = models_cfg["detectors"]
    training_cfg = models_cfg["training"]

    detector_keys = args.detectors
    bad = [d for d in detector_keys if d not in detectors_cfg]
    if bad:
        print(f"Unknown detectors: {bad}. Available: {list(detectors_cfg)}", file=sys.stderr)
        return 2
    bench_keys = args.benchmarks or list(datasets_cfg["datasets"].keys())
    seeds = args.seeds or list(training_cfg["seeds"])

    print("=" * 72)
    print("Adversarial-training control (register-matched training)")
    print("=" * 72)
    print(f"  detectors  : {detector_keys}")
    print(f"  benchmarks : {bench_keys}")
    print(f"  seeds      : {seeds}")
    print(f"  device     : {_select_device()}  bf16={_supports_bf16(_select_device())}")
    print()

    total = len(detector_keys) * len(bench_keys) * len(seeds)
    done = skipped = errored = 0
    t_global = time.monotonic()

    for arch_key in detector_keys:
        det_cfg = detectors_cfg[arch_key]
        if det_cfg["type"] != "huggingface":
            print(f"[skip] {arch_key}: adversarial control supports HF detectors only.")
            continue
        for bench in bench_keys:
            pool = _build_adv_pool(bench)
            if not pool.texts or 0 not in pool.labels or 1 not in pool.labels:
                print(f"[{bench}] SKIP: missing ar_train or train-claim AF data "
                      f"(real={pool.labels.count(0)}, fake={pool.labels.count(1)}). "
                      f"Run 32_generate_ar_train.py + 40_launder.py --v0_sources ar_train first.")
                continue
            for seed in seeds:
                tag = f"{arch_key}/{bench}/seed{seed}"
                cell_dir = _cell_dir(bench, arch_key, seed)
                if not args.no_resume and (cell_dir / "DONE").exists():
                    skipped += 1
                    print(f"  [{tag}] skipped (DONE present)")
                    continue
                print(f"\n----- {tag} -----")
                _set_seed(seed)
                tr_t, tr_l, va_t, va_l, manifest = _balance_and_split(pool, seed)
                print(f"  adv data: train={manifest['n_train']} "
                      f"(real {manifest['train_real']}/fake {manifest['train_fake']}), "
                      f"val={manifest['n_val']} | balanced/class={manifest['balanced_per_class']}")
                t_cell = time.monotonic()
                try:
                    log = _train_hf_adv(
                        arch_key=arch_key, detector_cfg=det_cfg, training_cfg=training_cfg,
                        seed=seed, cell_dir=cell_dir,
                        tr_texts=tr_t, tr_labels=tr_l, va_texts=va_t, va_labels=va_l)
                    cfg = {"arch": arch_key, "benchmark": bench, "seed": seed,
                           "regime": "adversarial", "detector": det_cfg, "training": training_cfg,
                           "hardware": _hardware_fingerprint(), "completed_at": _utc_now()}
                    (cell_dir / "training_config.json").write_text(
                        json.dumps(cfg, indent=2, default=str), encoding="utf-8")
                    (cell_dir / "training_log.json").write_text(
                        json.dumps(log, indent=2, default=str), encoding="utf-8")
                    (cell_dir / "adv_dataset_manifest.json").write_text(
                        json.dumps(manifest, indent=2), encoding="utf-8")
                    (cell_dir / "DONE").write_text(_utc_now() + "\n", encoding="utf-8")
                    done += 1
                    print(f"  [{tag}] trained ok best_val_fake_f1={log['best_val_fake_f1']:.4f} "
                          f"wall={time.monotonic()-t_cell:.1f}s")
                except Exception as exc:
                    errored += 1
                    print(f"  [{tag}] ERROR: {type(exc).__name__}: {exc}")
                    import traceback
                    traceback.print_exc()

                processed = done + skipped + errored
                wall = time.monotonic() - t_global
                rate = processed / wall if wall > 0 else 0
                eta = (total - processed) / rate if rate > 0 else 0
                print(f"  global: {processed}/{total}  ETA={int(eta//60)}m {int(eta%60)}s")

    print("\n" + "=" * 72)
    print(f"ADVERSARIAL TRAINING SUMMARY  trained={done} skipped={skipped} "
          f"errored={errored} total={total}")
    print("=" * 72)
    return 0 if errored == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
