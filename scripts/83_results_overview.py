"""T17a: results overview -- first-look summary of T14 detector evaluation.

Loads every results/eval/{trained_on}/{arch}/seed{n}/{eval_on}/results.json,
restricts to same-benchmark evaluation (eval_on == trained_on), averages over
the 5 seeds and the 3 V0 sources, and prints:

  PART 1  capacity ladder       baseline vs CF R3, all detectors x benchmarks
  PART 2  round progression     CF chain R1 -> R2 -> R3
  PART 3  chain comparison      CF vs PM vs WF at R3
  PART 4  hypothesis check      H1-H5 verdict vs the pre-registration

Metrics shown:
  recall = fake-class recall = detection rate on laundered fakes. Prevalence
           independent; the cleanest "did laundering evade the detector".
  auroc  = prevalence-independent ranking quality.
  f1     = fake-class F1 (the pre-reg primary metric; mildly inflated on
           laundered cells by the 200-real / ~1000-fake class imbalance).

This is a descriptive overview, not the full T17 (bootstrap CIs, McNemar,
BH-FDR live in the dedicated analysis script).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL = REPO_ROOT / "results" / "eval"

DETECTORS = [
    ("tfidf", "~50K"),
    ("bert_medium", "41M"),
    ("distilbert", "66M"),
    ("bert_base", "110M"),
    ("bert_large", "340M"),
    ("roberta_large", "355M"),
    ("longformer_large", "435M"),
]
SMALL = {"bert_medium", "distilbert", "bert_base"}      # <150M BERT-family (H1)
LARGE = {"bert_large", "roberta_large", "longformer_large"}  # >=300M (H2)
BENCHES = ["welfake", "gossipcop", "ifnd"]
SEEDS = [13, 21, 42, 87, 144]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _load_cells(detector: str, benchmark: str) -> list[dict]:
    """All same-benchmark eval cells for a (detector, benchmark), across seeds."""
    out = []
    for seed in SEEDS:
        p = EVAL / benchmark / detector / f"seed{seed}" / benchmark / "results.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        for c in d["cells"]:
            if c.get("status") == "ok":
                out.append(c)
    return out


def _agg(cells: list[dict], predicate, metric: str, pool: str = "mean") -> float | None:
    """Average `metric` over cells matching `predicate`. pool: mean|max chunk-pool."""
    key = f"metrics_{pool}_pool"
    vals = []
    for c in cells:
        if not predicate(c["cell_id"]):
            continue
        m = c[key].get(metric)
        if m:
            vals.append(m["point"])
    return _mean(vals)


def _is_baseline(cid): return cid == "baseline"
def _cf_r(cid, r): return cid.startswith("v1_minimal/") and cid.endswith(f"/cf/r{r}")
def _pm_r(cid, r): return cid.startswith("v1_minimal/") and cid.endswith(f"/pm/r{r}")
def _wf_r(cid, r): return cid.startswith("v1_minimal/") and cid.endswith(f"/wf/r{r}")
def _v2_cf_r(cid, r): return cid.startswith("v2_preservation/") and cid.endswith(f"/cf/r{r}")


def part1_capacity_ladder() -> dict:
    print("=" * 78)
    print("PART 1 — CAPACITY LADDER: baseline vs CF R3 (deepest cross-family attack)")
    print("=" * 78)
    print(f"{'detector':<17}{'params':<8}{'bench':<11}"
          f"{'base_rec':>9}{'CFR3_rec':>9}{'d_rec':>8}"
          f"{'base_AUC':>9}{'CFR3_AUC':>9}{'base_F1':>9}{'CFR3_F1':>9}")
    print("-" * 78)
    store = {}
    for det, params in DETECTORS:
        for b in BENCHES:
            cells = _load_cells(det, b)
            if not cells:
                print(f"{det:<17}{params:<8}{b:<11}{'-- no data --':>20}")
                continue
            base_rec = _agg(cells, _is_baseline, "fake_recall")
            cf3_rec = _agg(cells, lambda c: _cf_r(c, 3), "fake_recall")
            base_auc = _agg(cells, _is_baseline, "auroc")
            cf3_auc = _agg(cells, lambda c: _cf_r(c, 3), "auroc")
            base_f1 = _agg(cells, _is_baseline, "fake_f1")
            cf3_f1 = _agg(cells, lambda c: _cf_r(c, 3), "fake_f1")
            store[(det, b)] = dict(base_rec=base_rec, cf3_rec=cf3_rec,
                                   base_auc=base_auc, cf3_auc=cf3_auc,
                                   base_f1=base_f1, cf3_f1=cf3_f1)
            d_rec = (base_rec - cf3_rec) if (base_rec and cf3_rec) else None
            def f(x): return f"{x:.3f}" if x is not None else "  -  "
            print(f"{det:<17}{params:<8}{b:<11}"
                  f"{f(base_rec):>9}{f(cf3_rec):>9}{f(d_rec):>8}"
                  f"{f(base_auc):>9}{f(cf3_auc):>9}{f(base_f1):>9}{f(cf3_f1):>9}")
    print()
    return store


def part2_round_progression() -> None:
    print("=" * 78)
    print("PART 2 — ROUND PROGRESSION: fake-recall along the CF chain (V0 sources pooled)")
    print("=" * 78)
    print(f"{'detector':<17}{'bench':<11}{'CF_R1':>9}{'CF_R2':>9}{'CF_R3':>9}")
    print("-" * 78)
    for det, _ in DETECTORS:
        for b in BENCHES:
            cells = _load_cells(det, b)
            if not cells:
                continue
            r1 = _agg(cells, lambda c: _cf_r(c, 1), "fake_recall")
            r2 = _agg(cells, lambda c: _cf_r(c, 2), "fake_recall")
            r3 = _agg(cells, lambda c: _cf_r(c, 3), "fake_recall")
            def f(x): return f"{x:.3f}" if x is not None else "  -  "
            print(f"{det:<17}{b:<11}{f(r1):>9}{f(r2):>9}{f(r3):>9}")
    print()


def part3_chain_comparison() -> None:
    print("=" * 78)
    print("PART 3 — CHAIN COMPARISON at R3: fake-recall, CF vs PM vs WF")
    print("=" * 78)
    print(f"{'detector':<17}{'bench':<11}{'CF_R3':>9}{'PM_R3':>9}{'WF_R3':>9}"
          f"{'v2_CF_R3':>10}")
    print("-" * 78)
    for det, _ in DETECTORS:
        for b in BENCHES:
            cells = _load_cells(det, b)
            if not cells:
                continue
            cf = _agg(cells, lambda c: _cf_r(c, 3), "fake_recall")
            pm = _agg(cells, lambda c: _pm_r(c, 3), "fake_recall")
            wf = _agg(cells, lambda c: _wf_r(c, 3), "fake_recall")
            v2 = _agg(cells, lambda c: _v2_cf_r(c, 3), "fake_recall")
            def f(x): return f"{x:.3f}" if x is not None else "  -  "
            print(f"{det:<17}{b:<11}{f(cf):>9}{f(pm):>9}{f(wf):>9}{f(v2):>10}")
    print()


def part4_hypotheses(store: dict) -> None:
    print("=" * 78)
    print("PART 4 — HYPOTHESIS CHECK vs PRE-REGISTRATION (F1-based, as pre-reg specifies)")
    print("=" * 78)

    # H1: small BERT-family F1 drop >= 0.5 on CF R3, on BOTH welfake AND gossipcop.
    print("\nH1 capacity-collapse  (small <150M: F1 drop >=0.50 on CF R3, welfake AND gossipcop)")
    h1_ok = True
    for det in ["bert_medium", "distilbert", "bert_base"]:
        for b in ["welfake", "gossipcop"]:
            s = store.get((det, b))
            if not s or s["base_f1"] is None or s["cf3_f1"] is None:
                print(f"  {det}/{b}: no data")
                h1_ok = False
                continue
            drop = s["base_f1"] - s["cf3_f1"]
            verdict = "drop>=0.50 OK" if drop >= 0.50 else "drop<0.50 -> H1 NOT met"
            print(f"  {det}/{b}: F1 {s['base_f1']:.3f} -> {s['cf3_f1']:.3f}  "
                  f"drop={drop:+.3f}  [{verdict}]")
            if drop < 0.50:
                h1_ok = False
    print(f"  => H1 {'SUPPORTED' if h1_ok else 'NOT SUPPORTED'}")

    # H2: large >=300M F1 drop <= 0.15 on CF R3.
    print("\nH2 large-capacity-robustness  (>=300M: F1 drop <=0.15 on CF R3)")
    h2_ok = True
    for det in ["bert_large", "roberta_large", "longformer_large"]:
        for b in BENCHES:
            s = store.get((det, b))
            if not s or s["base_f1"] is None or s["cf3_f1"] is None:
                print(f"  {det}/{b}: no data")
                continue
            drop = s["base_f1"] - s["cf3_f1"]
            verdict = "OK" if drop <= 0.15 else "drop>0.15"
            print(f"  {det}/{b}: F1 {s['base_f1']:.3f} -> {s['cf3_f1']:.3f}  "
                  f"drop={drop:+.3f}  [{verdict}]")
            if drop > 0.15:
                h2_ok = False
    print(f"  => H2 {'consistent so far' if h2_ok else 'violated somewhere'}")

    print("\n(H3 family-effect, H4 ordering-null, H5 prompt-fabrication need the")
    print(" chain/prompt tables in PART 3 + the full bootstrap test in T17.)")
    print()


def main() -> int:
    if not EVAL.exists():
        print(f"ERROR: {EVAL} not found.", file=sys.stderr)
        return 1
    store = part1_capacity_ladder()
    part2_round_progression()
    part3_chain_comparison()
    part4_hypotheses(store)
    return 0


if __name__ == "__main__":
    sys.exit(main())
