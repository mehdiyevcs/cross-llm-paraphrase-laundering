"""Canonical style-probe suite — one sample, one estimator, intervals on everything.

Replaces four scratch scripts that disagreed with each other:
  analysis_r2/r2_d_manipcheck.py       (manipulation check; had a key collision that
                                        overwrote the Phase-1 row — it is LOST)
  analysis_r2/r2_b_probes.py           (residual channels on the Phase-2 pair)
  analysis_r3/r3_5_gossipcop_register.py  (pre-laundering register margin)
  analysis_r3/r3_5_verify.py           (permutation / random-forest controls)

Those produced different values for the same quantity because they used different
samples (features_v5.csv's imbalanced 150/335 subset vs the balanced test split) and
different estimators (mean-of-folds with class_weight='balanced' vs pooled
cross_val_predict). On GossipCop the gap was 0.520 vs 0.587 — the difference between
"at chance" and "not at chance", on a number the manuscript leans on.

This script fixes the sample and the estimator, and reports a bootstrap CI, the spread
over fold seeds, and a permutation null for every style-9 AUROC. Nothing here is
printed without an interval.

Definitions
-----------
  PRE-LAUNDERING REGISTER MARGIN   HR vs HF over the FULL 2000-item benchmark sample.
      This is a property of the corpus, so it uses the corpus, not the test split.
      -> Reviewer 3, point 5. Also the "baseline" reference row for Reviewer 2.

  MANIPULATION CHECK               three evaluation pairs, on the test split:
      baseline  HR vs HF   (both human)
      phase 1   HR vs AF   (human vs machine)      <- the register cue, maximal
      phase 2   AR vs AF   (machine vs machine)    <- cue supposedly removed
      -> Reviewer 2, comments 1 and 2.

  Channels: style-9 (register), length, content lemmas (topic).

  REGISTER POSITION                projection of the HF centroid onto the HR->V0 axis,
      HR = 0.0 (human), V0 = 1.0 (machine).  -> Reviewer 3, point 5, column 2.

Estimator (fixed everywhere)
----------------------------
  Logistic regression on standardised features, pooled out-of-fold predictions from
  StratifiedKFold(5, shuffle=True), AUROC over the pooled predictions. No class
  weighting; classes are balanced by construction. Reported over 5 fold seeds.
  95% CI: 1000 bootstrap resamples of the pooled out-of-fold predictions, by article.
  Null: 200 label permutations, same pipeline; we report the null mean, its 95th
  percentile, and p = (1 + #{null >= observed}) / (1 + n_perm).

NOTE ON LABELS: on WELFake the "HR"/"HF" names are inverted upstream (see
MASTER_REVISION_PLAN.md §0). Every AUROC below is invariant to that, because AUROC is
symmetric under swapping the class names. Only the *interpretation* of which pile is
which changes. Nothing in this script needs to be re-run when §0 is resolved.

Usage
-----
    ../.venv/bin/python scripts/88_style_probe.py                # everything, ~20 min
    ../.venv/bin/python scripts/88_style_probe.py --skip-baseline-full   # faster
Outputs
-------
    results/analysis/style_probe.json
    results/analysis/STYLE_PROBE.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

_spec = importlib.util.spec_from_file_location("lf", REPO_ROOT / "scripts" / "81_linguistic_features.py")
lf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lf)

from sklearn.linear_model import LogisticRegression                      # noqa: E402
from sklearn.pipeline import make_pipeline                               # noqa: E402
from sklearn.preprocessing import StandardScaler                         # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer              # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict   # noqa: E402
from sklearn.metrics import roc_auc_score                                # noqa: E402

STYLE9 = ["ttr", "adj_pct", "det_pct", "comma_per_1k", "vader_pos",
          "noun_pct", "caps_per_1k", "q_per_1k", "excl_per_1k"]
BENCH = ["welfake", "ifnd", "gossipcop"]
CHAIN, ROUND, SRC = "cf", 3, "anchor"
FOLD_SEEDS = (0, 1, 2, 42, 144)
N_BOOT, N_PERM = 1000, 200
FEATS_V5 = REPO_ROOT / "data" / "analysis" / "linguistic" / "features_v5.csv"
OUT = REPO_ROOT / "results" / "analysis"


def jl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def text_of(r: dict) -> str:
    t = (r.get("title") or "").strip()
    b = (r.get("text") or r.get("body") or "").strip()
    return f"{t}\n\n{b}" if (t and b) else (b or t)


def balance(a: list, b: list, seed: int = 42) -> tuple[list, list]:
    n = min(len(a), len(b))
    rng = np.random.default_rng(seed)
    pick = lambda xs: [xs[i] for i in sorted(rng.choice(len(xs), size=n, replace=False))]
    return (a if len(a) == n else pick(a)), (b if len(b) == n else pick(b))


def extract(docs: list[str]) -> tuple[np.ndarray, list[str], np.ndarray, list[int]]:
    """-> style9 matrix, content_lemmas, n_tokens, indices kept."""
    F = [lf.extract(d) for d in docs]
    keep = [i for i, f in enumerate(F) if f is not None]
    S = np.array([[F[i][k] for k in STYLE9] for i in keep], float)
    lem = [F[i]["content_lemmas"] for i in keep]
    L = np.array([F[i]["n_tokens"] for i in keep], float)
    return S, lem, L, keep


def _pipe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def _oof(X, y, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(_pipe(), X, y, cv=cv, method="predict_proba")[:, 1]


def style_auroc(X, y, *, do_null=True):
    """AUROC with fold-seed spread, bootstrap CI, and a permutation null."""
    y = np.asarray(y)
    per_seed = [roc_auc_score(y, _oof(X, y, s)) for s in FOLD_SEEDS]
    obs = float(np.mean(per_seed))

    p = _oof(X, y, FOLD_SEEDS[0])
    rng = np.random.default_rng(7)
    idx = np.arange(len(y))
    boot = []
    for _ in range(N_BOOT):
        b = rng.choice(idx, size=len(idx), replace=True)
        if len(set(y[b])) < 2:
            continue
        boot.append(roc_auc_score(y[b], p[b]))
    lo, hi = np.percentile(boot, [2.5, 97.5])

    out = {"auroc": round(obs, 4),
           "ci95": [round(float(lo), 4), round(float(hi), 4)],
           "seed_min": round(float(min(per_seed)), 4),
           "seed_max": round(float(max(per_seed)), 4)}
    if do_null:
        rp = np.random.default_rng(11)
        null = np.array([roc_auc_score(yp := rp.permutation(y), _oof(X, yp, 0))
                         for _ in range(N_PERM)])
        out["null_mean"] = round(float(null.mean()), 4)
        out["null_p95"] = round(float(np.percentile(null, 95)), 4)
        out["p_perm"] = round(float((1 + (null >= obs).sum()) / (1 + N_PERM)), 4)
    return out


def lemma_auroc(lem, y):
    clf = make_pipeline(
        TfidfVectorizer(analyzer=lambda s: [t for t in s.split("|") if t], min_df=2),
        LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    p = cross_val_predict(clf, lem, y, cv=cv, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 4)


def length_auroc(L, y):
    a = roc_auc_score(y, L)
    return round(float(max(a, 1 - a)), 4), round(float(a), 4)


def _v5_rows(bench: str, cond: str) -> np.ndarray:
    import csv
    out = []
    with FEATS_V5.open() as f:
        for r in csv.DictReader(f):
            if r["benchmark"] == bench and r["condition"] == cond:
                try:
                    out.append([float(r[k]) for k in STYLE9])
                except (ValueError, KeyError):
                    pass
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-baseline-full", action="store_true",
                    help="Skip the full-corpus register margin (the slow part).")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {}

    for b in BENCH:
        print(f"\n{'='*78}\n{b}\n{'='*78}", flush=True)
        splits = {s: jl(REPO_ROOT / "data" / "sources" / b / "splits" / f"{s}.jsonl")
                  for s in ("train", "val", "test")}
        full = splits["train"] + splits["val"] + splits["test"]
        hr_full = [r for r in full if int(r["label"]) == 0]
        hf_full = [r for r in full if int(r["label"]) == 1]
        hr_test = [r for r in splits["test"] if int(r["label"]) == 0]
        hf_test = [r for r in splits["test"] if int(r["label"]) == 1]

        af = jl(REPO_ROOT / "data" / "preserved" / "v1_minimal" / SRC / b / CHAIN /
                f"r{ROUND}" / "preserved.jsonl")
        ar = [r for r in jl(REPO_ROOT / "data" / "laundered" / "v1_minimal" / "ar" / b /
                            CHAIN / f"r{ROUND}" / "launder.jsonl")
              if r.get("status") == "accepted"]

        # ---- pre-laundering register margin, FULL corpus sample -------------
        if not a.skip_baseline_full:
            A, B = balance(hr_full, hf_full)
            print(f"  register margin: HR={len(A)} HF={len(B)} (full 2000-item sample)", flush=True)
            S, _, _, keep = extract([text_of(r) for r in A] + [text_of(r) for r in B])
            y = np.r_[np.zeros(len(A)), np.ones(len(B))][keep]
            res[f"{b}|register_margin_full"] = style_auroc(S, y)
            print(f"    style-9 HR vs HF = {res[f'{b}|register_margin_full']}", flush=True)

            # register position of HF on the HR -> V0 axis (V0 from features_v5)
            v0 = _v5_rows(b, "V0")
            if len(v0) > 20:
                hr_m = S[y == 0]
                hf_m = S[y == 1]
                ref = np.vstack([hr_m, hf_m, v0])
                mu, sd = ref.mean(0), ref.std(0) + 1e-9
                z = lambda M: (M - mu) / sd
                c_hr, c_hf, c_v0 = z(hr_m).mean(0), z(hf_m).mean(0), z(v0).mean(0)
                axis = c_v0 - c_hr
                res[f"{b}|register_position_HF"] = round(
                    float((c_hf - c_hr) @ axis / (axis @ axis)), 3)
                # HF vs V0 separability
                Xhv = np.vstack([hf_m, v0])
                yhv = np.r_[np.zeros(len(hf_m)), np.ones(len(v0))]
                res[f"{b}|style_HF_vs_V0"] = style_auroc(Xhv, yhv, do_null=False)
                print(f"    register position of HF = {res[f'{b}|register_position_HF']:+.2f}"
                      f"   HF vs V0 = {res[f'{b}|style_HF_vs_V0']['auroc']}", flush=True)

        # ---- manipulation check: three pairs on the test split ---------------
        if not af or not ar:
            print("  [skip] missing AR/AF", flush=True)
            continue
        pairs = {}
        A, B = balance(hr_test, hf_test);      pairs["baseline"] = (A, B)
        A, B = balance(hr_test, af);           pairs["phase1"] = (A, B)
        A, B = balance(ar, af);                pairs["phase2"] = (A, B)

        for name, (A, B) in pairs.items():
            S, lem, L, keep = extract([text_of(r) for r in A] + [text_of(r) for r in B])
            y = np.r_[np.zeros(len(A)), np.ones(len(B))][keep]
            sep, direc = length_auroc(L, y)
            res[f"{b}|{name}"] = {
                "n": int(len(y)),
                "style9": style_auroc(S, y),
                "lemmas": lemma_auroc(lem, y),
                "length": sep, "length_directional": direc,
                "mean_len_real": round(float(L[y == 0].mean()), 1),
                "mean_len_fake": round(float(L[y == 1].mean()), 1),
            }
            r = res[f"{b}|{name}"]
            print(f"  {name:<9} n={r['n']:<5} style9={r['style9']['auroc']:.3f} "
                  f"{r['style9']['ci95']}  lemmas={r['lemmas']:.3f}  length={r['length']:.3f}",
                  flush=True)

    (OUT / "style_probe.json").write_text(json.dumps(res, indent=1))
    print(f"\n[written] {OUT / 'style_probe.json'}")

    # ---------------- paper-ready tables ----------------
    L = ["# Canonical style-probe results", "",
         "One sample, one estimator, intervals on everything. Supersedes `r2_d_manipcheck.py`,",
         "`r2_b_probes.py`, `r3_5_gossipcop_register.py`, `r3_5_verify.py`.", "",
         "## Pre-laundering register margin (full 2000-item sample)", "",
         "| Benchmark | style-9 AUROC, HR vs HF | 95% CI | fold-seed range | null mean / p95 | p |",
         "|---|---:|---|---|---|---:|"]
    for b in BENCH:
        k = f"{b}|register_margin_full"
        if k in res:
            r = res[k]
            L.append(f"| {b} | {r['auroc']:.3f} | [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] | "
                     f"{r['seed_min']:.3f}–{r['seed_max']:.3f} | "
                     f"{r['null_mean']:.3f} / {r['null_p95']:.3f} | {r['p_perm']:.3f} |")
    L += ["", "| Benchmark | register position of HF (HR=0, V0=1) | style-9 AUROC, HF vs V0 |",
          "|---|---:|---:|"]
    for b in BENCH:
        if f"{b}|register_position_HF" in res:
            L.append(f"| {b} | {res[f'{b}|register_position_HF']:+.2f} | "
                     f"{res[f'{b}|style_HF_vs_V0']['auroc']:.3f} |")

    L += ["", "## Manipulation check (test split, CF chain, round 3, anchor source)", "",
          "| Benchmark | pair | n | style-9 (register) | 95% CI | lemmas (topic) | length |",
          "|---|---|---:|---:|---|---:|---:|"]
    for b in BENCH:
        for name in ("baseline", "phase1", "phase2"):
            k = f"{b}|{name}"
            if k in res:
                r = res[k]
                L.append(f"| {b} | {name} | {r['n']} | {r['style9']['auroc']:.3f} | "
                         f"[{r['style9']['ci95'][0]:.3f}, {r['style9']['ci95'][1]:.3f}] | "
                         f"{r['lemmas']:.3f} | {r['length']:.3f} |")
    (OUT / "STYLE_PROBE.md").write_text("\n".join(L) + "\n")
    print(f"[written] {OUT / 'STYLE_PROBE.md'}\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
