"""T17b: Phase 1 vs Phase 2 comparison -- the style-confound test.

Phase 1 (results/eval/)            : HR (untouched human) vs preserved-AF.
Phase 2 (results/eval_symmetric/)  : laundered-AR        vs preserved-AF.

The only thing that changes between the two is the negative class: Phase 2
launders the real side as well, removing the human-vs-AI style cue. The AF
positive class is identical. So the Phase 1 -> Phase 2 metric drop is, by
construction, the share of the detector's performance that came from
detecting AI-register rather than detecting falsehood.

Reads same-benchmark eval cells, matched by cell_id (v1_minimal CF/PM/WF
R2/R3), averaged over 5 seeds x 3 AF V0-sources.

Headline metric: AUROC (prevalence-independent). If Phase 2 AUROC collapses
toward 0.5-0.65, the detectors were doing style classification and
paraphrase laundering defeats them -> the "style attack" thesis is shown.

Usage
-----
    python scripts/85_phase_comparison.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL1 = REPO_ROOT / "results" / "eval"
EVAL2 = REPO_ROOT / "results" / "eval_symmetric"

DETECTORS = ["tfidf", "bert_medium", "distilbert", "bert_base",
             "bert_large", "roberta_large", "longformer_large"]
BENCHES = ["welfake", "gossipcop", "ifnd"]
SEEDS = [13, 21, 42, 87, 144]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _load_cells(root: Path, detector: str, benchmark: str) -> list[dict]:
    out = []
    for seed in SEEDS:
        p = root / benchmark / detector / f"seed{seed}" / benchmark / "results.json"
        if not p.exists():
            continue
        for c in json.load(open(p))["cells"]:
            if c.get("status") == "ok":
                out.append(c)
    return out


def _agg(cells, predicate, metric: str) -> float | None:
    vals = []
    for c in cells:
        if not predicate(c["cell_id"]):
            continue
        m = c["metrics_mean_pool"].get(metric)
        if m:
            vals.append(m["point"])
    return _mean(vals)


def _is_cf_r3(cid): return cid.startswith("v1_minimal/") and cid.endswith("/cf/r3")
def _is_v1_laundered(cid): return cid.startswith("v1_minimal/")


def main() -> int:
    if not EVAL2.exists():
        print(f"ERROR: {EVAL2} not found -- run 70_evaluate.py --mode symmetric first.",
              file=sys.stderr)
        return 1

    print("=" * 88)
    print("PHASE 1 (HR vs AF)  vs  PHASE 2 (laundered-AR vs AF)  -- the style-confound test")
    print("=" * 88)
    print(f"{'detector':<16}{'bench':<10}"
          f"{'P1 AUROC':>10}{'P2 AUROC':>10}{'dAUROC':>9}"
          f"{'P1 F1':>9}{'P2 F1':>9}{'dF1':>8}")
    print("-" * 88)

    rows = []
    for det in DETECTORS:
        for b in BENCHES:
            c1 = _load_cells(EVAL1, det, b)
            c2 = _load_cells(EVAL2, det, b)
            if not c1 or not c2:
                tag = "P1 missing" if not c1 else "P2 missing"
                print(f"{det:<16}{b:<10}{'-- ' + tag + ' --':>30}")
                continue
            # CF R3 headline
            p1_auc = _agg(c1, _is_cf_r3, "auroc")
            p2_auc = _agg(c2, _is_cf_r3, "auroc")
            p1_f1 = _agg(c1, _is_cf_r3, "fake_f1")
            p2_f1 = _agg(c2, _is_cf_r3, "fake_f1")
            d_auc = (p1_auc - p2_auc) if (p1_auc and p2_auc) else None
            d_f1 = (p1_f1 - p2_f1) if (p1_f1 and p2_f1) else None
            rows.append((det, b, p1_auc, p2_auc, d_auc))

            def f(x): return f"{x:.3f}" if x is not None else "  -  "
            print(f"{det:<16}{b:<10}"
                  f"{f(p1_auc):>10}{f(p2_auc):>10}{f(d_auc):>9}"
                  f"{f(p1_f1):>9}{f(p2_f1):>9}{f(d_f1):>8}")

    print()
    print("Interpretation (CF R3, the deepest cross-family attack):")
    print("  dAUROC = Phase1 AUROC - Phase2 AUROC. Large positive dAUROC means the")
    print("  detector's Phase-1 performance was largely the human-vs-AI style cue.")
    collapsed = [r for r in rows if r[4] is not None and r[3] is not None and r[3] < 0.70]
    held = [r for r in rows if r[4] is not None and r[3] is not None and r[3] >= 0.85]
    print()
    if collapsed:
        print(f"  STYLE-ATTACK SIGNATURE: {len(collapsed)} (detector,benchmark) cells fall to")
        print(f"  Phase-2 AUROC < 0.70 -- near-chance once both classes are AI-laundered:")
        for det, b, a1, a2, d in collapsed:
            print(f"    {det}/{b}: AUROC {a1:.3f} -> {a2:.3f}")
    if held:
        print(f"  HELD (Phase-2 AUROC >= 0.85, genuine veracity signal): "
              f"{', '.join(f'{d}/{b}' for d,b,_,_,_ in held)}")
    if not collapsed and not held:
        print("  Mixed / intermediate -- inspect per-cell.")
    print()
    print("Note: this is descriptive. The pre-registered verdict needs the bootstrap")
    print("CIs + McNemar tests from the full T17 analysis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
