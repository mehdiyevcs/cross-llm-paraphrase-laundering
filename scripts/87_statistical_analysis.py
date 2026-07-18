"""T17: statistical analysis of the Phase-1 -> Phase-2 detection collapse.

For every (detector, benchmark, chain, round) cell, tests whether detection
AUROC differs significantly between:
  Phase 1  -- HR (untouched human-real) vs AF      (standard evaluation)
  Phase 2  -- laundered-AR vs AF                   (register-controlled)

Method
------
  CLUSTER bootstrap over unique article ids, 2000 resamples (pre-reg sec. 12).
  The earlier implementation resampled prediction ROWS, which treats the five
  seed replicates of every article (and fifteen of every real article, since the
  three V0 sources share one negative class) as independent. That understated
  the variance and narrowed every CI by a factor of roughly 1.4 to 2.9.
  Phase 1 and Phase 2 are independent test sets (the negative class differs),
  so each AUROC is bootstrapped independently; the difference distribution is
  formed across matched bootstrap indices. Reports:
    - Phase-1 AUROC with 95% percentile CI
    - Phase-2 AUROC with 95% percentile CI  (+ flag if CI includes 0.50 = chance)
    - delta-AUROC (P1 - P2) with 95% CI
    - one-sided bootstrap p-value  P(delta <= 0)
  p-values are Benjamini-Hochberg FDR-corrected at q=0.05 across the family.

Predictions are pooled over the 5 seeds and 3 V0-sources per cell; same-
benchmark evaluation only (eval_on == trained_on).

Output
------
  Console tables per benchmark + a summary.
  results/analysis/t17_phase_significance.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
E1 = REPO_ROOT / "results" / "eval"
E2 = REPO_ROOT / "results" / "eval_symmetric"
OUT = REPO_ROOT / "results" / "analysis"

DETECTORS = ["tfidf", "bert_medium", "distilbert", "bert_base",
             "bert_large", "roberta_large", "longformer_large"]
BENCHES = ["welfake", "gossipcop", "ifnd"]
SEEDS = [13, 21, 42, 87, 144]
CHAINS = ["cf", "pm", "wf"]
ROUNDS = [2, 3]
N_BOOT = 2000   # cluster bootstrap is cheap; 2000 tightens the p-value floor
BOOT_SEED = 42
FDR_Q = 0.05


def _load_predictions(root: Path, detector: str, benchmark: str) -> list[dict]:
    """All same-benchmark per-article predictions for a (detector, benchmark),
    pooled across the 5 seeds."""
    rows = []
    for seed in SEEDS:
        p = root / benchmark / detector / f"seed{seed}" / benchmark / "predictions.jsonl"
        if not p.exists():
            continue
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _cell_arrays(rows: list[dict], chain: str, round_n: int):
    """y_true, scores, article ids for a (chain, round) cell, v1 prompt, pooled over V0-sources."""
    suffix = f"/{chain}/r{round_n}"
    y, s, ids = [], [], []
    for r in rows:
        cid = r.get("eval_cell", "")
        if cid.startswith("v1_minimal/") and cid.endswith(suffix):
            y.append(int(r["true_label"]))
            s.append(float(r["score_mean"]))
            ids.append(str(r["id"]))
    return (np.asarray(y, dtype=np.int64), np.asarray(s, dtype=np.float64),
            np.asarray(ids, dtype=object))


def _bootstrap_auroc(y: np.ndarray, s: np.ndarray, ids: np.ndarray,
                     n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """CLUSTER bootstrap: resample unique article ids, gathering all rows per drawn id.

    The previous implementation resampled prediction ROWS. `_load_predictions` concatenates
    five training seeds, and the three V0 sources share the same real articles, so the pooled
    set holds five replicates of every fake article and fifteen of every real one. Resampling
    rows treats those replicates as independent observations and understates the variance:
    measured CI widening (cluster / naive) was 1.38x to 2.92x across four probe cells.

    The correct unit is the article. We draw unique `id` values with replacement and take all
    rows belonging to each drawn id, which preserves the within-article correlation induced by
    seeds and by the shared negative class.
    """
    rng = np.random.default_rng(seed)

    # group row indices by article id
    order = np.argsort(ids, kind="stable")
    ids_sorted = ids[order]
    boundaries = np.flatnonzero(np.r_[True, ids_sorted[1:] != ids_sorted[:-1], True])
    groups = [order[boundaries[i]:boundaries[i + 1]] for i in range(len(boundaries) - 1)]
    n_clusters = len(groups)

    out = np.full(n_boot, np.nan)
    for k in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([groups[j] for j in pick])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        out[k] = roc_auc_score(yb, s[idx])
    return out


def _bh_fdr(pvals: list[float], q: float = FDR_Q) -> list[bool]:
    """Benjamini-Hochberg: returns a reject mask aligned to the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    reject = [False] * m
    max_k = -1
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= (rank / m) * q:
            max_k = rank
    for rank, i in enumerate(order, start=1):
        if rank <= max_k:
            reject[i] = True
    return reject


def main() -> int:
    if not E2.exists():
        print(f"ERROR: {E2} not found.", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)

    records = []
    print(f"Computing CLUSTER bootstrap distributions ({N_BOOT} resamples per cell, resampling unique article ids)...")
    for det in DETECTORS:
        for b in BENCHES:
            r1 = _load_predictions(E1, det, b)
            r2 = _load_predictions(E2, det, b)
            if not r2:
                continue
            for chain in CHAINS:
                for rd in ROUNDS:
                    y2, s2, id2 = _cell_arrays(r2, chain, rd)
                    if len(y2) < 20 or len(np.unique(y2)) < 2:
                        continue
                    boot2 = _bootstrap_auroc(y2, s2, id2, seed=BOOT_SEED)
                    p2 = roc_auc_score(y2, s2)
                    p2_lo, p2_hi = np.nanpercentile(boot2, [2.5, 97.5])

                    rec = {
                        "detector": det, "benchmark": b, "chain": chain, "round": rd,
                        "n_p2": int(len(y2)), "n_p2_articles": int(len(set(id2))),
                        "p2_auroc": p2, "p2_lo": p2_lo, "p2_hi": p2_hi,
                        "p2_at_chance": bool(p2_lo <= 0.5 <= p2_hi),
                    }

                    y1, s1, id1 = _cell_arrays(r1, chain, rd)
                    if len(y1) >= 20 and len(np.unique(y1)) >= 2:
                        boot1 = _bootstrap_auroc(y1, s1, id1, seed=BOOT_SEED)
                        p1 = roc_auc_score(y1, s1)
                        p1_lo, p1_hi = np.nanpercentile(boot1, [2.5, 97.5])
                        diff = boot1 - boot2
                        diff = diff[~np.isnan(diff)]
                        d_point = p1 - p2
                        d_lo, d_hi = np.percentile(diff, [2.5, 97.5])
                        pval = float(np.mean(diff <= 0.0))  # one-sided: P1 not > P2
                        rec.update({
                            "n_p1": int(len(y1)), "n_p1_articles": int(len(set(id1))),
                            "p1_auroc": p1, "p1_lo": p1_lo, "p1_hi": p1_hi,
                            "delta": d_point, "delta_lo": d_lo, "delta_hi": d_hi,
                            "pval": pval,
                        })
                    else:
                        rec.update({"n_p1": 0, "p1_auroc": None, "pval": None})
                    records.append(rec)

    # BH-FDR across all cells that have a p-value.
    tested = [r for r in records if r.get("pval") is not None]
    pvals = [max(r["pval"], 1.0 / N_BOOT) for r in tested]  # floor at 1/n_boot
    reject = _bh_fdr(pvals, FDR_Q)
    for r, rej in zip(tested, reject):
        r["fdr_significant"] = bool(rej)
        r["pval_floored"] = max(r["pval"], 1.0 / N_BOOT)

    # ---- console report ----
    for b in BENCHES:
        print("\n" + "=" * 94)
        print(f"  {b.upper()}  — Phase-1 vs Phase-2 detection AUROC (95% bootstrap CI, BH-FDR q=0.05)")
        print("=" * 94)
        print(f"  {'detector':<16}{'chain/rd':<9}{'P1 AUROC [95% CI]':>24}"
              f"{'P2 AUROC [95% CI]':>24}{'dAUROC [95% CI]':>21}  sig")
        print("  " + "-" * 90)
        for r in [x for x in records if x["benchmark"] == b]:
            cr = f"{r['chain'].upper()} R{r['round']}"
            if r.get("p1_auroc") is not None:
                p1s = f"{r['p1_auroc']:.3f} [{r['p1_lo']:.3f},{r['p1_hi']:.3f}]"
                p2s = f"{r['p2_auroc']:.3f} [{r['p2_lo']:.3f},{r['p2_hi']:.3f}]"
                ds = f"{r['delta']:+.3f} [{r['delta_lo']:+.3f},{r['delta_hi']:+.3f}]"
                sig = "***" if r.get("fdr_significant") else "ns"
                chance = " @chance" if r["p2_at_chance"] else ""
                print(f"  {r['detector']:<16}{cr:<9}{p1s:>24}{p2s:>24}{ds:>21}  {sig}{chance}")
            else:
                p2s = f"{r['p2_auroc']:.3f} [{r['p2_lo']:.3f},{r['p2_hi']:.3f}]"
                chance = " @chance" if r["p2_at_chance"] else ""
                print(f"  {r['detector']:<16}{cr:<9}{'(P1 missing)':>24}{p2s:>24}{'':>21}  -{chance}")

    # ---- summary ----
    sig = [r for r in tested if r.get("fdr_significant")]
    at_chance = [r for r in records if r["p2_at_chance"]]
    print("\n" + "=" * 94)
    print("  SUMMARY")
    print("=" * 94)
    print(f"  cells tested (P1 vs P2)            : {len(tested)}")
    print(f"  significant P1>P2 collapse (FDR)   : {len(sig)} / {len(tested)}")
    print(f"  cells where Phase-2 CI includes 0.5 (statistically at chance): {len(at_chance)}")
    for b in BENCHES:
        bt = [r for r in tested if r["benchmark"] == b]
        bs = [r for r in bt if r.get("fdr_significant")]
        bc = [r for r in records if r["benchmark"] == b and r["p2_at_chance"]]
        if bt:
            md = float(np.mean([r["delta"] for r in bt]))
            print(f"    {b:<11}: {len(bs)}/{len(bt)} significant collapse, "
                  f"mean dAUROC={md:+.3f}, {len(bc)} cells at chance")

    # ---- csv ----
    import csv
    cols = ["detector", "benchmark", "chain", "round", "n_p1", "n_p2",
            "p1_auroc", "p1_lo", "p1_hi", "p2_auroc", "p2_lo", "p2_hi",
            "p2_at_chance", "delta", "delta_lo", "delta_hi", "pval",
            "pval_floored", "fdr_significant"]
    csv_path = OUT / "t17_phase_significance.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)
    print(f"\n  full table -> {csv_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
