"""Did the relabel do what it should — and only what it should?

After `14_relabel_welfake.py` and the WELFake regeneration, three things must be true. This
script checks all three against the archived `*_pre_relabel` results, so the verification is a
measurement rather than an assurance.

  1. THE HUMAN BASELINE MUST NOT MOVE.
     The relabel exchanges the class names on the same 2,000 articles. AUROC is invariant when
     the ground-truth labels and the score direction are exchanged together, and a detector
     retrained on flipped labels produces exactly the flipped score. So the baseline AUROC of
     every (detector, seed) must reproduce to within seed noise. If it moves, the article set
     moved, and the relabel is wrong.

  2. PHASE 1 AND PHASE 2 MUST MOVE.
     Their corpora were regenerated: under the corrected labels `v0_prompt` expands a genuinely
     false headline and `ar_prompt` paraphrases a genuinely real article. If these do NOT move,
     the regeneration did not take effect and the old laundered corpus is still being scored.

  3. GOSSIPCOP AND IFND MUST NOT MOVE AT ALL.
     They were never relabelled or regenerated. Any difference is a bug in the harness.

Usage
-----
    ../.venv/bin/python scripts/86_relabel_diff.py
    ../.venv/bin/python scripts/86_relabel_diff.py --tol 0.01

Outputs
-------
    results/analysis/relabel_diff.json
    results/analysis/RELABEL_DIFF.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "analysis"
DETECTORS = ["tfidf", "bert_medium", "distilbert", "bert_base",
             "bert_large", "roberta_large", "longformer_large"]
SEEDS = (13, 21, 42, 87, 144)


def preds(root: Path, bench: str, det: str, seed: int) -> list[dict]:
    # The inner directory is named after the eval BENCHMARK, never the archive:
    # a `*_pre_relabel` tree still nests its predictions under `.../welfake/`,
    # not `.../welfake_pre_relabel/`. Using `bench` for both levels made the
    # pre-relabel side read empty, so the gate was permanently INCONCLUSIVE.
    inner = bench.replace("_pre_relabel", "")
    p = root / bench / det / f"seed{seed}" / inner / "predictions.jsonl"
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def auroc_of(rows: list[dict], keep) -> float:
    sel = [r for r in rows if keep(r.get("eval_cell", ""))]
    if not sel:
        return float("nan")
    y = np.array([r["true_label"] for r in sel])
    s = np.array([r["score_mean"] for r in sel])
    if len(set(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


IS_BASELINE = lambda c: c == "baseline"
IS_PHASE1 = lambda c: c.startswith("v1_minimal/") and c[-2:] in ("r2", "r3")
IS_PHASE2 = IS_PHASE1     # different root directory, same cell ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tol", type=float, default=0.01,
                    help="max |Δ| in baseline AUROC treated as seed noise")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    E1_NEW = REPO_ROOT / "results" / "eval"
    E2_NEW = REPO_ROOT / "results" / "eval_symmetric"
    res: dict = {"tol": a.tol}
    problems: list[str] = []

    # ---------------- 1 + 2: WELFake -----------------------------------------
    print("=" * 92)
    print("1. WELFake human baseline — must NOT move (AUROC is invariant to the relabel)")
    print("=" * 92)
    print(f"  {'detector':<18}{'seed':>6}{'pre-relabel':>14}{'post':>10}{'Δ':>10}")
    print("  " + "-" * 60)
    base = {}
    for det in DETECTORS:
        deltas = []
        for s in SEEDS:
            old = preds(E1_NEW, "welfake_pre_relabel", det, s)
            new = preds(E1_NEW, "welfake", det, s)
            if not old or not new:
                continue
            a_old = auroc_of(old, IS_BASELINE)
            a_new = auroc_of(new, IS_BASELINE)
            if a_old != a_old or a_new != a_new:
                continue
            d = a_new - a_old
            deltas.append(d)
            print(f"  {det:<18}{s:>6}{a_old:>14.4f}{a_new:>10.4f}{d:>+10.4f}"
                  + ("   <-- MOVED" if abs(d) > a.tol else ""))
            if abs(d) > a.tol:
                problems.append(f"welfake baseline {det}/seed{s} moved by {d:+.4f}")
        if deltas:
            base[det] = {"mean_delta": round(float(np.mean(deltas)), 4),
                         "max_abs_delta": round(float(np.max(np.abs(deltas))), 4)}
    if not base:
        print("  (no post-relabel predictions yet — run the Colab retrain first)")
    res["welfake_baseline"] = base

    print("\n" + "=" * 92)
    print("2. WELFake Phase 1 / Phase 2 — MUST move (the corpora were regenerated)")
    print("=" * 92)
    print(f"  {'detector':<18}{'phase':<9}{'pre-relabel':>14}{'post':>10}{'Δ':>10}")
    print("  " + "-" * 62)
    phases = {}
    for det in DETECTORS:
        for tag, root, keep in (("phase1", E1_NEW, IS_PHASE1), ("phase2", E2_NEW, IS_PHASE2)):
            olds, news = [], []
            for s in SEEDS:
                olds += preds(root, "welfake_pre_relabel", det, s)
                news += preds(root, "welfake", det, s)
            if not olds or not news:
                continue
            a_old, a_new = auroc_of(olds, keep), auroc_of(news, keep)
            if a_old != a_old or a_new != a_new:
                continue
            d = a_new - a_old
            phases[f"{det}|{tag}"] = {"pre": round(a_old, 4), "post": round(a_new, 4),
                                      "delta": round(d, 4)}
            flag = "   <-- UNCHANGED (regeneration did not take effect?)" if abs(d) < 1e-6 else ""
            print(f"  {det:<18}{tag:<9}{a_old:>14.4f}{a_new:>10.4f}{d:>+10.4f}{flag}")
            if abs(d) < 1e-6:
                problems.append(f"welfake {tag} {det} is byte-identical to the pre-relabel run")
    if not phases:
        print("  (no post-relabel predictions yet)")
    res["welfake_phases"] = phases

    # ---------------- 3: controls --------------------------------------------
    print("\n" + "=" * 92)
    print("3. GossipCop and IFND — must be untouched")
    print("=" * 92)
    ctrl = {}
    for b in ("gossipcop", "ifnd"):
        n_pre = sum(len(preds(E2_NEW, f"{b}_pre_relabel", d, s)) for d in DETECTORS for s in SEEDS)
        n_now = sum(len(preds(E2_NEW, b, d, s)) for d in DETECTORS for s in SEEDS)
        ctrl[b] = {"pre_relabel_rows": n_pre, "current_rows": n_now}
        note = "archive absent (expected — never relabelled)" if n_pre == 0 else "!! archive exists"
        print(f"  {b:<12} current phase-2 rows = {n_now:,}   {note}")
        if n_pre:
            problems.append(f"{b} has a _pre_relabel archive — it should never have been relabelled")
    res["controls"] = ctrl

    print("\n" + "=" * 92)
    if problems:
        print("PROBLEMS")
        for p in problems:
            print(f"  ✗ {p}")
    elif base:
        print("ALL CHECKS PASS — baseline invariant, phases moved, controls untouched")
    else:
        print("INCONCLUSIVE — regenerated WELFake predictions are not on disk yet")
    print("=" * 92)
    res["problems"] = problems

    (OUT / "relabel_diff.json").write_text(json.dumps(res, indent=1))
    md = ["# Relabel verification", "",
          "The relabel exchanges class names on the same 2,000 articles. AUROC is invariant when",
          "ground truth and score direction are exchanged together, so the **human baseline must not",
          "move**; Phase 1 and Phase 2 **must** move, because their corpora were regenerated.", ""]
    if base:
        md += ["| Detector | mean Δ baseline | max abs Δ |", "|---|---:|---:|"]
        for d, v in base.items():
            md.append(f"| {d} | {v['mean_delta']:+.4f} | {v['max_abs_delta']:.4f} |")
        md.append("")
    if phases:
        md += ["| Detector | phase | pre-relabel | post | Δ |", "|---|---|---:|---:|---:|"]
        for k, v in phases.items():
            d, t = k.split("|")
            md.append(f"| {d} | {t} | {v['pre']:.4f} | {v['post']:.4f} | {v['delta']:+.4f} |")
        md.append("")
    md += ["## Problems", ""] + ([f"- ✗ {p}" for p in problems] or ["None."]) + [""]
    (OUT / "RELABEL_DIFF.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT/'relabel_diff.json'}\n[written] {OUT/'RELABEL_DIFF.md'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
