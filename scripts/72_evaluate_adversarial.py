"""Adversarial-training control: evaluate S0 vs adversarially-trained detectors
on a leak-free, test-claim-restricted Phase 2 protocol, and emit a comparison.

Reuses 70_evaluate.py's exact scoring code (imported, not reimplemented) so the
numbers are directly comparable to the published Phase 2 results. The only
difference from the published symmetric eval is that BOTH classes are restricted
to TEST claim ids, which removes any train/test overlap for the adversarially
trained detector (its training fakes were TRAIN-claim AF; its training reals were
ar_train). The S0 detector is re-scored on the identical restricted test set so
the S0-vs-adversarial comparison is apples to apples.

Phase 2 cells per benchmark: v0 in {anchor,gpt,gemini} x chain in {cf,pm,wf}
x round in {2,3} = 18 cells. Negative = laundered-AR (test); Positive =
preserved-AF restricted to test claim ids; balanced 50/50 (seed 42).

Inputs
------
  data/detectors/{bench}/{arch}/seed{n}/        (S0 checkpoints, from 60)
  data/detectors_adv/{bench}/{arch}/seed{n}/    (adversarial checkpoints, from 61)
  data/laundered/v1_minimal/ar/{bench}/{chain}/r{round}/launder.jsonl  (test AR)
  data/preserved/v1_minimal/{v0}/{bench}/{chain}/r{round}/preserved.jsonl
  data/sources/{bench}/splits/test.jsonl        (to resolve test claim ids)

Outputs
-------
  results/eval_adversarial/{bench}/{arch}/comparison.json    (per-seed, per-cell)
  results/eval_adversarial/ADVERSARIAL_COMPARISON.md         (paper-ready table)

Usage
-----
    python scripts/72_evaluate_adversarial.py
    python scripts/72_evaluate_adversarial.py --benchmarks welfake --seeds 42
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Import 70_evaluate.py for identical scoring (module name starts with a digit).
# Register in sys.modules BEFORE exec_module: Python 3.12+/3.14 dataclass
# processing resolves a class's __module__ via sys.modules, which raises
# AttributeError if the still-executing module is not yet registered.
_spec = importlib.util.spec_from_file_location(
    "eval70", REPO_ROOT / "scripts" / "70_evaluate.py")
m70 = importlib.util.module_from_spec(_spec)
sys.modules["eval70"] = m70
_spec.loader.exec_module(m70)

CHAINS = ("cf", "pm", "wf")
ROUNDS = (2, 3)
AF_V0_SOURCES = ("anchor", "gpt", "gemini")
BALANCE_SEED = 42


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _test_fake_claim_ids(benchmark: str) -> set[str]:
    p = REPO_ROOT / "data" / "sources" / benchmark / "splits" / "test.jsonl"
    return {str(r["id"]) for r in _load_jsonl(p) if int(r["label"]) == 1}


def _build_test_cell(benchmark: str, v0: str, chain: str, r: int,
                     test_fake: set[str]) -> tuple[list[str], list[int]]:
    """Negative = test AR; Positive = preserved-AF restricted to test claim ids.
    Balanced 50/50 deterministically (seed 42), mirroring 70._build_symmetric_eval_set."""
    ar_path = (REPO_ROOT / "data" / "laundered" / "v1_minimal" / "ar" /
               benchmark / chain / f"r{r}" / "launder.jsonl")
    af_path = (REPO_ROOT / "data" / "preserved" / "v1_minimal" / v0 /
               benchmark / chain / f"r{r}" / "preserved.jsonl")
    ar = m70._laundered_accepted(ar_path)
    af = [rec for rec in _load_jsonl(af_path)
          if str(rec.get("claim_id", "")) in test_fake]
    if not ar or not af:
        return [], []
    n = min(len(ar), len(af))
    ar = sorted(ar, key=lambda r: str(r.get("id", "")))
    af = sorted(af, key=lambda r: str(r.get("laundered_id", "")))
    ar = random.Random(BALANCE_SEED).sample(ar, n)
    af = random.Random(BALANCE_SEED).sample(af, n)
    texts = [m70._concat_title_body(r) for r in ar] + [m70._concat_title_body(r) for r in af]
    labels = [0] * n + [1] * n
    return texts, labels


def _score(model_pack, det_cfg, chunking_cfg, texts):
    kind, model_or_pipe, tokenizer = model_pack
    if kind == "tfidf":
        return m70._score_tfidf(model_or_pipe, texts)
    if det_cfg["type"] == "huggingface" and int(det_cfg.get("max_length", 512)) >= 4096:
        return m70._score_hf_native_long(model_or_pipe, tokenizer, texts,
                                         max_length=int(det_cfg["max_length"]), batch_size=8)
    window = int(chunking_cfg.get("window_size", 512))
    mean, _max = m70._score_hf_chunked_both(model_or_pipe, tokenizer, texts,
                                            window_size=window, gpu_batch=32)
    return mean


def _eval_regime(detectors_root: Path, benchmark: str, arch: str, seed: int,
                 det_cfg: dict, chunking_cfg: dict, test_fake: set[str]) -> list[dict]:
    cell_dir = detectors_root / benchmark / arch / f"seed{seed}"
    if not (cell_dir / "DONE").exists():
        return []
    pack = m70._load_detector(arch, cell_dir, det_cfg)
    rows = []
    try:
        for v0 in AF_V0_SOURCES:
            for chain in CHAINS:
                for r in ROUNDS:
                    texts, labels = _build_test_cell(benchmark, v0, chain, r, test_fake)
                    if not texts:
                        continue
                    scores = _score(pack, det_cfg, chunking_cfg, texts)
                    au = m70._auroc(np.asarray(labels), np.asarray(scores))
                    rows.append({"v0": v0, "chain": chain, "round": r, "auroc": float(au),
                                 "n": len(labels)})
    finally:
        try:
            import torch
            if pack[0] == "hf":
                del pack
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return rows


def _agg(rows: list[dict]) -> dict:
    if not rows:
        return {"mean_18": float("nan"), "wf_r3": float("nan"), "n_cells": 0}
    au = [r["auroc"] for r in rows if not np.isnan(r["auroc"])]
    wf = [r["auroc"] for r in rows
          if r["chain"] == "wf" and r["round"] == 3 and not np.isnan(r["auroc"])]
    return {"mean_18": float(np.mean(au)) if au else float("nan"),
            "wf_r3": float(np.mean(wf)) if wf else float("nan"),
            "n_cells": len(au)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--detectors", nargs="+", default=["roberta_large"])
    parser.add_argument("--benchmarks", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    models_cfg = _load_yaml("models.yaml")
    datasets_cfg = _load_yaml("datasets.yaml")
    detectors_cfg = models_cfg["detectors"]
    chunking_cfg = models_cfg["chunking"]
    training_cfg = models_cfg["training"]

    arch_keys = args.detectors
    bench_keys = args.benchmarks or list(datasets_cfg["datasets"].keys())
    seeds = args.seeds or list(training_cfg["seeds"])

    s0_root = REPO_ROOT / "data" / "detectors"
    adv_root = REPO_ROOT / "data" / "detectors_adv"

    print("=" * 72)
    print("Adversarial-training control: S0 vs adversarial, test-claim-restricted Phase 2")
    print("=" * 72)
    print(f"  detectors  : {arch_keys}")
    print(f"  benchmarks : {bench_keys}")
    print(f"  seeds      : {seeds}")
    print(f"  device     : {m70._select_device()}")
    print()

    md = ["# Adversarial-training control: Phase 2 (test-claim-restricted)", "",
          "Fake-class AUROC (%), mean over seeds. **mean18** = mean over the 18 "
          "Phase 2 cells; **WF R3** = within-family chain, round 3 (strongest "
          "collapse). S0 = trained on human text (HR vs HF); ADV = trained in the "
          "register-matched space (laundered-AR-train vs train-claim AF).", "",
          "| Benchmark | Detector | S0 mean18 | ADV mean18 | Δ mean18 | S0 WF R3 | ADV WF R3 | Δ WF R3 |",
          "|---|---|---|---|---|---|---|---|"]

    for arch in arch_keys:
        det_cfg = detectors_cfg[arch]
        for bench in bench_keys:
            test_fake = _test_fake_claim_ids(bench)
            s0_seed_aggs, adv_seed_aggs = [], []
            per_seed = {}
            for seed in seeds:
                s0_rows = _eval_regime(s0_root, bench, arch, seed, det_cfg, chunking_cfg, test_fake)
                adv_rows = _eval_regime(adv_root, bench, arch, seed, det_cfg, chunking_cfg, test_fake)
                s0_a, adv_a = _agg(s0_rows), _agg(adv_rows)
                per_seed[seed] = {"s0": s0_a, "adv": adv_a,
                                  "s0_cells": s0_rows, "adv_cells": adv_rows}
                if s0_a["n_cells"]:
                    s0_seed_aggs.append(s0_a)
                if adv_a["n_cells"]:
                    adv_seed_aggs.append(adv_a)
                print(f"  [{arch}/{bench}/seed{seed}] "
                      f"S0 mean18={s0_a['mean_18']*100:.2f} wfr3={s0_a['wf_r3']*100:.2f} | "
                      f"ADV mean18={adv_a['mean_18']*100:.2f} wfr3={adv_a['wf_r3']*100:.2f}")

            def _m(aggs, key):
                vals = [a[key] for a in aggs if not np.isnan(a[key])]
                return float(np.mean(vals)) if vals else float("nan")

            s0_m18, adv_m18 = _m(s0_seed_aggs, "mean_18"), _m(adv_seed_aggs, "mean_18")
            s0_wf, adv_wf = _m(s0_seed_aggs, "wf_r3"), _m(adv_seed_aggs, "wf_r3")

            out_dir = REPO_ROOT / "results" / "eval_adversarial" / bench / arch
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "comparison.json").write_text(json.dumps({
                "benchmark": bench, "arch": arch, "seeds": seeds,
                "s0_mean18": s0_m18, "adv_mean18": adv_m18,
                "s0_wf_r3": s0_wf, "adv_wf_r3": adv_wf,
                "delta_mean18": (adv_m18 - s0_m18) if not (np.isnan(s0_m18) or np.isnan(adv_m18)) else None,
                "delta_wf_r3": (adv_wf - s0_wf) if not (np.isnan(s0_wf) or np.isnan(adv_wf)) else None,
                "per_seed": per_seed,
            }, indent=2), encoding="utf-8")

            def _f(x):
                return "n/a" if np.isnan(x) else f"{x*100:.2f}"

            def _d(a, b):
                if np.isnan(a) or np.isnan(b):
                    return "n/a"
                return f"{(b-a)*100:+.2f}"

            md.append(f"| {bench} | {arch} | {_f(s0_m18)} | {_f(adv_m18)} | "
                      f"{_d(s0_m18, adv_m18)} | {_f(s0_wf)} | {_f(adv_wf)} | {_d(s0_wf, adv_wf)} |")

    md += ["", "_Interpretation: a large positive Δ means adversarial (register-matched) "
           "training RECOVERS veracity discrimination that S0 lacked, i.e. the S0 collapse "
           "was a training-distribution shortcut. A Δ near zero means the benchmark carries "
           "little veracity signal for this detector to learn even when register is removed._"]

    md_path = REPO_ROOT / "results" / "eval_adversarial" / "ADVERSARIAL_COMPARISON.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"Wrote {md_path.relative_to(REPO_ROOT)}")
    print("=" * 72)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
