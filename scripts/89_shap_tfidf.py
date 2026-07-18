"""Exact SHAP attributions for the TF-IDF + logistic-regression detector.

Answers Reviewer 1, Comment 15, which asks for SHAP. The reviewer is right that Section 5
showed laundering changes the text but never showed the detectors respond to those changes.

WHY NO `shap` DEPENDENCY IS NEEDED
----------------------------------
For a linear model f(x) = w·x + b, the interventional Shapley value of feature j on
instance i has a closed form (Lundberg & Lee 2017, "Linear SHAP", eq. 10):

    phi_ij = w_j * (x_ij - E[x_j])

with base value phi_0 = w·E[x] + b. This is EXACT: no sampling, no background-set
approximation error, no `shap` install. It is exactly what
`shap.LinearExplainer(model, X, feature_perturbation="independent")` computes, and the
script asserts the efficiency property   sum_j phi_ij + phi_0 == f(x_i)   to prove it.

TF-IDF + logistic regression is such a model, which is why the reviewer's request is
answerable exactly for this detector and only approximately for the transformers (for
which see integrated gradients).

WHAT IS REPORTED
----------------
The 20 token features with the largest mean |phi| under the human baseline, and under
Phase 2, side by side. Expect baseline attribution on register-ish tokens (function words,
sensationalist vocabulary, punctuation-adjacent tokens) and Phase-2 attribution to flatten.
If instead it concentrates on topical content tokens, that supports the paper's own finding
that TF-IDF is the most robust detector on WELFake precisely because it keeps crude topical
signal. Report whatever appears.

Usage
-----
    ../.venv/bin/python scripts/89_shap_tfidf.py                       # welfake, seed 42
    ../.venv/bin/python scripts/89_shap_tfidf.py --benchmarks welfake gossipcop ifnd

If the detector is absent (data/detectors/ is empty locally), train it first -- it takes
about a second:

    ../.venv/bin/python scripts/60_train_detectors.py --detectors tfidf \
        --benchmarks welfake --seeds 42

Outputs
-------
    results/analysis/shap_tfidf.json
    results/analysis/SHAP_TFIDF.md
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

_spec = importlib.util.spec_from_file_location("eval70", REPO_ROOT / "scripts" / "70_evaluate.py")
m70 = importlib.util.module_from_spec(_spec)
sys.modules["eval70"] = m70
_spec.loader.exec_module(m70)

OUT = REPO_ROOT / "results" / "analysis"
TOP_K = 20


def _detector_dir(bench: str, seed: int) -> Path:
    return REPO_ROOT / "data" / "detectors" / bench / "tfidf" / f"seed{seed}"


def linear_shap(vec, clf, X_texts: list[str], background_mean: np.ndarray):
    """Exact interventional Shapley values for a linear model on TF-IDF features.

    phi_ij = w_j * (x_ij - E[x_j]);  phi_0 = w.E[x] + b;  sum_j phi_ij + phi_0 = f(x_i).
    """
    X = vec.transform(X_texts)                       # sparse (n, d)
    w = clf.coef_.ravel()
    b = float(clf.intercept_[0])
    phi0 = float(w @ background_mean + b)

    # phi = X * w  -  E[x] * w   (row-wise); keep sparse for the first term
    contrib = X.multiply(w).tocsr()                  # sparse (n, d); .multiply() yields COO
    const = background_mean * w                      # dense (d,)
    # mean |phi| per feature over instances, without densifying (n, d)
    abs_sum = np.abs(contrib.toarray() - const).sum(axis=0) if X.shape[1] < 60000 else None
    if abs_sum is None:                              # fall back: chunk
        abs_sum = np.zeros(X.shape[1])
        for s in range(0, X.shape[0], 256):
            abs_sum += np.abs(contrib[s:s + 256].toarray() - const).sum(axis=0)
    mean_abs = abs_sum / X.shape[0]

    signed_sum = np.asarray(contrib.sum(axis=0)).ravel() - const * X.shape[0]
    mean_signed = signed_sum / X.shape[0]

    # efficiency check on a few rows
    margins = np.asarray(X @ w).ravel() + b
    row_phi = np.asarray(contrib[:5].toarray()) - const
    recon = row_phi.sum(axis=1) + phi0
    max_err = float(np.max(np.abs(recon - margins[:5])))
    return mean_abs, mean_signed, phi0, max_err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmarks", nargs="+", default=["welfake"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    models_cfg = m70._load_yaml("models.yaml")
    det_cfg = models_cfg["detectors"]["tfidf"]
    res: dict = {}
    md = ["# Exact SHAP for the TF-IDF detector", "",
          "Linear model ⇒ interventional Shapley values are closed-form and exact",
          "(Lundberg & Lee 2017, Linear SHAP): `phi_ij = w_j (x_ij − E[x_j])`.", ""]

    for bench in a.benchmarks:
        cell = _detector_dir(bench, a.seed)
        if not (cell / "DONE").exists():
            print(f"[{bench}] no trained TF-IDF at {cell}.\n"
                  f"  Train it (~1 s):\n"
                  f"    ../.venv/bin/python scripts/60_train_detectors.py --detectors tfidf "
                  f"--benchmarks {bench} --seeds {a.seed}", file=sys.stderr)
            continue

        kind, pipe, _ = m70._load_detector("tfidf", cell, det_cfg)
        assert kind == "tfidf"
        vec = pipe.named_steps.get("tfidfvectorizer") or pipe[0]
        clf = pipe.named_steps.get("logisticregression") or pipe[-1]
        names = np.array(vec.get_feature_names_out())

        # background = the training distribution the detector was fitted on
        train = m70._load_jsonl(REPO_ROOT / "data" / "sources" / bench / "splits" / "train.jsonl")
        bg = vec.transform([m70._concat_title_body(r) for r in train])
        bg_mean = np.asarray(bg.mean(axis=0)).ravel()

        # regime 1: the human baseline test pair
        base_cell = m70._baseline_cell(bench)
        texts_b, labels_b, _ = m70._build_eval_set(base_cell)

        # regime 2: the Phase-2 register-controlled pair, pooled over chains/rounds
        texts_p: list[str] = []
        for c in m70._enumerate_symmetric_cells(bench):
            t, _, _ = m70._build_symmetric_eval_set(c)
            texts_p.extend(t)
        if not texts_p:
            print(f"[{bench}] no Phase-2 eval sets found; skipping", file=sys.stderr)
            continue

        out_b = linear_shap(vec, clf, texts_b, bg_mean)
        out_p = linear_shap(vec, clf, texts_p, bg_mean)
        for tag, (ma, ms, phi0, err) in (("baseline", out_b), ("phase2", out_p)):
            assert err < 1e-6, f"{bench}/{tag}: efficiency violated, max err {err:.2e}"
            print(f"[{bench}] {tag:<9} n={len(texts_b) if tag=='baseline' else len(texts_p):<6} "
                  f"phi_0={phi0:+.4f}  efficiency max|err|={err:.2e}  "
                  f"total attribution mass={ma.sum():.4f}")

        ma_b, ms_b, _, _ = out_b
        ma_p, ms_p, _, _ = out_p
        top_b = np.argsort(-ma_b)[:TOP_K]
        top_p = np.argsort(-ma_p)[:TOP_K]

        res[bench] = {
            "n_baseline": len(texts_b), "n_phase2": len(texts_p),
            "total_abs_attribution_baseline": float(ma_b.sum()),
            "total_abs_attribution_phase2": float(ma_p.sum()),
            "top_baseline": [{"token": names[j], "mean_abs_shap": float(ma_b[j]),
                              "mean_signed_shap": float(ms_b[j])} for j in top_b],
            "top_phase2": [{"token": names[j], "mean_abs_shap": float(ma_p[j]),
                            "mean_signed_shap": float(ms_p[j])} for j in top_p],
        }

        flat = ma_p.sum() / ma_b.sum() if ma_b.sum() else float("nan")
        print(f"[{bench}] total |attribution| Phase 2 / baseline = {flat:.3f}"
              f"  ({'flattens' if flat < 1 else 'grows'})\n")

        md += [f"## {bench}", "",
               f"Total mean |SHAP| mass: baseline {ma_b.sum():.4f}, Phase 2 {ma_p.sum():.4f} "
               f"(ratio {flat:.3f}).", "",
               "| rank | baseline token | mean abs SHAP | signed | Phase-2 token | mean abs SHAP | signed |",
               "|---:|---|---:|---:|---|---:|---:|"]
        for r in range(TOP_K):
            jb, jp = top_b[r], top_p[r]
            md.append(f"| {r+1} | `{names[jb]}` | {ma_b[jb]:.4f} | {ms_b[jb]:+.4f} "
                      f"| `{names[jp]}` | {ma_p[jp]:.4f} | {ms_p[jp]:+.4f} |")
        md += ["", "Positive signed SHAP pushes the score toward the class labelled 1.", ""]

    if not res:
        print("nothing computed", file=sys.stderr)
        return 1
    (OUT / "shap_tfidf.json").write_text(json.dumps(res, indent=1))
    (OUT / "SHAP_TFIDF.md").write_text("\n".join(md) + "\n")
    print(f"[written] {OUT / 'shap_tfidf.json'}\n[written] {OUT / 'SHAP_TFIDF.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
