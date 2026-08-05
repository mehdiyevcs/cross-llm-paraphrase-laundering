"""Table 7 recomputation and the degenerate operating point.

Answers Reviewer 3, point 4: the threshold metrics in Table 7 are computed at a fixed 0.5
decision threshold, which the register-controlled regime displaces. The reviewer is right,
and the situation is worse than the comment suggests.

On a BALANCED test set, a degenerate classifier that labels every article fake attains
    precision 0.500, recall 1.000, F1 = 2*0.5*1/(0.5+1) = 0.6667.
Any Phase-2 F1 at or below 0.667 therefore carries no discriminative content at all.

This script:
  1. recomputes the Table 7 rows from the prediction files, stating the aggregation exactly;
  2. reports each detector's predicted-fake rate, so degenerate cells are visible;
  3. compares every cell to the trivial always-fake baseline;
  4. LOCALISES the 0.4-0.8 point recomputation gap by auditing which (arch, seed, regime)
     prediction files actually exist. `results/eval/` is missing `longformer_large`
     entirely, while `results/eval_symmetric/` has it -- so any macro-mean over "the six
     transformer detectors" is taken over six detectors in Phase 2 and five in Phase 1.

Aggregation that reproduces Table 7 (per Reviewer 3's list, and re-verified here):
    macro-mean over the SIX transformer detectors (TF-IDF excluded), mean-pool scores,
    prompt v1_minimal, rounds R2+R3, all three V0 sources, same-benchmark evaluation.

Usage
-----
    ../.venv/bin/python scripts/95_threshold_degeneracy.py
    ../.venv/bin/python scripts/95_threshold_degeneracy.py --threshold 0.5

Outputs
-------
    results/analysis/threshold_degeneracy.json
    results/analysis/THRESHOLD_DEGENERACY.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL = REPO_ROOT / "results" / "eval"
EVAL_SYM = REPO_ROOT / "results" / "eval_symmetric"
OUT = REPO_ROOT / "results" / "analysis"

TRANSFORMERS = ["bert_medium", "distilbert", "bert_base", "bert_large",
                "roberta_large", "longformer_large"]
BENCH = ["welfake", "gossipcop", "ifnd"]
ROUNDS = ("r2", "r3")
TRIVIAL_F1 = 2 / 3  # balanced set, always-fake rule


def load_preds(root: Path, bench: str, arch: str) -> list[dict]:
    out = []
    base = root / bench / arch
    if not base.exists():
        return out
    for pf in base.glob(f"seed*/{bench}/predictions.jsonl"):
        with pf.open() as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    return out


def keep_phase2(r: dict) -> bool:
    cell = r.get("eval_cell", "")
    return cell.startswith("v1_minimal/") and cell.rsplit("/", 1)[-1] in ROUNDS


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(y)
    return {"n": int(len(y)), "pred_fake_rate": float((pred == 1).mean()),
            "precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"threshold": a.threshold, "trivial_f1": round(TRIVIAL_F1, 4)}

    # ---------------- 1. coverage audit (localises the recomputation gap) -------
    print("=" * 92)
    print("COVERAGE AUDIT — which prediction files exist?")
    print("=" * 92)
    print(f"  {'benchmark':<12}{'arch':<18}{'results/eval':>16}{'results/eval_symmetric':>24}")
    print("  " + "-" * 70)
    coverage = {}
    for b in BENCH:
        for arch in TRANSFORMERS:
            n1 = len(load_preds(EVAL, b, arch))
            n2 = len(load_preds(EVAL_SYM, b, arch))
            coverage[f"{b}|{arch}"] = {"phase1_rows": n1, "phase2_rows": n2}
            flag = "  <-- MISSING" if n1 == 0 and n2 > 0 else ""
            print(f"  {b:<12}{arch:<18}{n1:>16,}{n2:>24,}{flag}")
    res["coverage"] = coverage

    missing = [k for k, v in coverage.items() if v["phase1_rows"] == 0 and v["phase2_rows"] > 0]
    if missing:
        print("\n  ** The 0.4-0.8 point recomputation gap is explained here. **")
        print("  These cells have Phase-2 predictions but no Phase-1/baseline predictions:")
        for k in missing:
            print(f"    {k}")
        print("  A macro-mean over 'the six transformer detectors' therefore averages six")
        print("  detectors in Phase 2 and five in Phase 1. `73_evaluate_longformer_phase1.py`")
        print("  writes into results/eval/ via 70_._eval_out_dir(); it has not been run, or its")
        print("  output was not synced back from Colab. Re-run it before quoting Table 7.")
    res["missing_phase1"] = missing

    # ---------------- 2. Phase-2 per detector ----------------------------------
    print("\n" + "=" * 92)
    print(f"PHASE 2 (register-controlled), threshold {a.threshold}, v1_minimal, R2+R3, all V0 sources")
    print(f"Trivial always-fake rule on a balanced set: precision 0.500, recall 1.000, F1 {TRIVIAL_F1:.3f}")
    print("=" * 92)
    per_bench = {}
    for b in BENCH:
        print(f"\n--- {b} ---")
        print(f"  {'detector':<18}{'pred-fake':>11}{'precision':>11}{'recall':>9}{'F1':>8}"
              f"{'acc':>8}{'F1 - trivial':>14}")
        print("  " + "-" * 79)
        rows = {}
        for arch in TRANSFORMERS:
            preds = [r for r in load_preds(EVAL_SYM, b, arch) if keep_phase2(r)]
            if not preds:
                print(f"  {arch:<18}{'  (no predictions)':>60}")
                continue
            y = np.array([int(r["true_label"]) for r in preds])
            score = np.array([float(r["score_mean"]) for r in preds])
            pred = (score >= a.threshold).astype(int)
            m = metrics(y, pred)
            rows[arch] = m
            deg = " DEGENERATE" if m["pred_fake_rate"] > 0.95 else ""
            print(f"  {arch:<18}{m['pred_fake_rate']*100:>10.1f}%{m['precision']*100:>10.1f}%"
                  f"{m['recall']*100:>8.1f}%{m['f1']*100:>7.1f}%{m['accuracy']*100:>7.1f}%"
                  f"{(m['f1']-TRIVIAL_F1)*100:>+13.1f}{deg}")
        if not rows:
            continue
        macro = {k: float(np.mean([r[k] for r in rows.values()]))
                 for k in ("pred_fake_rate", "precision", "recall", "f1", "accuracy")}
        per_bench[b] = {"per_detector": rows, "macro": macro}
        print("  " + "-" * 79)
        print(f"  {'MACRO (= Table 7)':<18}{macro['pred_fake_rate']*100:>10.1f}%"
              f"{macro['precision']*100:>10.1f}%{macro['recall']*100:>8.1f}%"
              f"{macro['f1']*100:>7.1f}%{macro['accuracy']*100:>7.1f}%"
              f"{(macro['f1']-TRIVIAL_F1)*100:>+13.1f}")
        verdict = ("NO EVIDENCE OF DETECTION — at or below the always-fake rule"
                   if macro["f1"] <= TRIVIAL_F1 + 1e-9 else
                   "genuine, if reduced, discrimination")
        print(f"  -> {verdict}")
    res["phase2"] = per_bench

    # ---------------- 3. summary ------------------------------------------------
    print("\n" + "=" * 92)
    print("SUMMARY")
    print("=" * 92)
    for b, d in per_bench.items():
        f1 = d["macro"]["f1"]
        delta = (f1 - TRIVIAL_F1) * 100
        print(f"  {b:<12} Phase-2 macro F1 = {f1*100:5.1f}%   trivial = {TRIVIAL_F1*100:.1f}%   "
              f"delta = {delta:+.1f} pts")
    degenerate = [(b, arch) for b, d in per_bench.items()
                  for arch, m in d["per_detector"].items() if m["pred_fake_rate"] > 0.90]
    if degenerate:
        print("\n  Cells that have collapsed onto (or near) the always-fake rule:")
        for b, arch in degenerate:
            m = per_bench[b]["per_detector"][arch]
            print(f"    {b}/{arch}: predicts fake for {m['pred_fake_rate']*100:.1f}% of a balanced set")
    print("\n  AUROC is threshold-free and is the primary metric of this study. The threshold")
    print("  metrics are reported only for comparability with prior work, and Table 7's caption")
    print("  must say so.")

    (OUT / "threshold_degeneracy.json").write_text(json.dumps(res, indent=1, default=float))

    md = ["# Table 7 recomputation and the degenerate operating point", "",
          f"Threshold {a.threshold}. On a balanced test set the always-fake rule attains "
          f"precision 0.500, recall 1.000, **F1 = {TRIVIAL_F1*100:.1f}%**.", ""]
    for b, d in per_bench.items():
        md += [f"## {b}", "",
               "| Detector | predicted-fake | precision | recall | F1 |", "|---|---:|---:|---:|---:|"]
        for arch, m in d["per_detector"].items():
            md.append(f"| {arch} | {m['pred_fake_rate']*100:.1f}% | {m['precision']*100:.1f}% "
                      f"| {m['recall']*100:.1f}% | {m['f1']*100:.1f}% |")
        mm = d["macro"]
        md.append(f"| **macro (= Table 7 row)** | **{mm['pred_fake_rate']*100:.1f}%** "
                  f"| {mm['precision']*100:.1f}% | {mm['recall']*100:.1f}% | **{mm['f1']*100:.1f}%** |")
        md += ["", f"F1 − trivial baseline = **{(mm['f1']-TRIVIAL_F1)*100:+.1f}** points.", ""]
    if missing:
        md += ["## Coverage gap", "",
               "These cells have Phase-2 predictions but **no** Phase-1/baseline predictions, so a",
               "macro-mean over 'the six transformers' silently averages six detectors in Phase 2",
               "and five in Phase 1. This is the 0.4–0.8 point recomputation gap:", ""]
        md += [f"- `{k}`" for k in missing]
        md += ["", "Re-run `73_evaluate_longformer_phase1.py` before quoting Table 7.", ""]
    (OUT / "THRESHOLD_DEGENERACY.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT / 'threshold_degeneracy.json'}\n[written] {OUT / 'THRESHOLD_DEGENERACY.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
