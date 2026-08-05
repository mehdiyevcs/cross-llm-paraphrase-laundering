"""Are the nine style features SUFFICIENT to reconstruct what the transformers learn?

Answers Reviewer 1, Comment 15, part 1. The reviewer's objection is that Section 5 shows
laundering changes the text along stylistic dimensions but never shows the DETECTORS respond
to those dimensions. This is the sufficiency test.

DISTINCT FROM `88_style_probe.py`. That script fits ORACLE probes -- cross-validated *on*
each evaluation pair -- which bound the separable information present in that pair. This one
fits a TRANSFER probe that mirrors the S0 detector regime exactly:

    train  : the nine features, HR vs HF, on the TRAIN SPLIT only. Human text only.
             No laundered text is ever seen in training, exactly as for the transformers.
    eval 1 : HR vs HF on the TEST SPLIT          -- the human baseline
    eval 2 : laundered-AR vs preserved-AF        -- Phase 2, per chain x round

The standardiser is fitted on the training fold only, so nothing leaks.

PRE-COMMITTED INTERPRETATION (write this down before you look)
--------------------------------------------------------------
  baseline high (>~0.90 on WELFake) AND Phase 2 ~ 0.50
      The nine features are SUFFICIENT to reconstruct the baseline separation, and register
      matching destroys exactly the information they carry. Direct support for the mechanism.

  baseline high, Phase 2 also high
      The features survive laundering, so they are not what the transformers lose. The
      mechanism claim weakens; Section 5 becomes characterisation, not mechanism.

  baseline low (< 0.75)
      The nine features never carried the baseline signal. Section 5's framing is wrong.
      Report it honestly.

  WELFake pattern != GossipCop / IFND pattern
      Expected and welcome: it mirrors the style-reliance spectrum.

Note the comparison that matters is not the probe against 0.50, but the probe against the
TRANSFORMERS on the same pair. A probe that reaches the transformer baseline and then falls
with it is evidence the transformers ride the same channel.

Usage
-----
    ../.venv/bin/python scripts/96_style_sufficiency.py
    ../.venv/bin/python scripts/96_style_sufficiency.py --benchmarks gossipcop ifnd

Outputs
-------
    results/analysis/style_sufficiency.json
    results/analysis/STYLE_SUFFICIENCY.md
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

from sklearn.linear_model import LogisticRegression      # noqa: E402
from sklearn.pipeline import make_pipeline               # noqa: E402
from sklearn.preprocessing import StandardScaler         # noqa: E402
from sklearn.metrics import roc_auc_score                # noqa: E402

STYLE9 = ["ttr", "adj_pct", "det_pct", "comma_per_1k", "vader_pos",
          "noun_pct", "caps_per_1k", "q_per_1k", "excl_per_1k"]
BENCH = ["welfake", "ifnd", "gossipcop"]
CHAINS = ("cf", "pm", "wf")
ROUNDS = (2, 3)
SRC = "anchor"
N_BOOT = 1000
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


def feats(docs: list[str]) -> tuple[np.ndarray, list[int]]:
    F = [lf.extract(d) for d in docs]
    keep = [i for i, f in enumerate(F) if f is not None]
    return np.array([[F[i][k] for k in STYLE9] for i in keep], float), keep


def balanced(a: list, b: list, seed: int = 42) -> tuple[list, list]:
    n = min(len(a), len(b))
    rng = np.random.default_rng(seed)
    pick = lambda xs: [xs[i] for i in sorted(rng.choice(len(xs), size=n, replace=False))]
    return (a if len(a) == n else pick(a)), (b if len(b) == n else pick(b))


def auroc_ci(y: np.ndarray, s: np.ndarray, seed: int = 7) -> tuple[float, float, float]:
    obs = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(y))
    for _ in range(N_BOOT):
        b = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        vals.append(roc_auc_score(y[b], s[b]))
    return obs, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmarks", nargs="+", default=BENCH)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    res: dict = {}
    md = ["# Are the nine style features sufficient?", "",
          "A logistic regression on the nine features, trained on **human text only**",
          "(HR vs HF, train split), then applied unchanged to the human baseline test pair and to",
          "the Phase-2 pair. This mirrors the S0 detector regime: no laundered text in training.", "",
          "| Benchmark | pair | n | AUROC | 95% CI |", "|---|---|---:|---:|---|"]

    for b in a.benchmarks:
        tr = jl(REPO_ROOT / "data" / "sources" / b / "splits" / "train.jsonl")
        te = jl(REPO_ROOT / "data" / "sources" / b / "splits" / "test.jsonl")
        if not tr or not te:
            print(f"[{b}] splits missing; skipping", file=sys.stderr)
            continue

        hr_tr = [r for r in tr if int(r["label"]) == 0]
        hf_tr = [r for r in tr if int(r["label"]) == 1]
        print(f"\n[{b}] training the probe on {len(hr_tr)}+{len(hf_tr)} human articles...", flush=True)
        Xtr, keep = feats([text_of(r) for r in hr_tr] + [text_of(r) for r in hf_tr])
        ytr = np.r_[np.zeros(len(hr_tr)), np.ones(len(hf_tr))][keep]

        # standardiser fitted on the training fold only
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        probe.fit(Xtr, ytr)

        # ---- eval 1: human baseline, test split
        hr_te, hf_te = balanced([r for r in te if int(r["label"]) == 0],
                                [r for r in te if int(r["label"]) == 1])
        Xb, keep = feats([text_of(r) for r in hr_te] + [text_of(r) for r in hf_te])
        yb = np.r_[np.zeros(len(hr_te)), np.ones(len(hf_te))][keep]
        sb = probe.predict_proba(Xb)[:, 1]
        obs, lo, hi = auroc_ci(yb, sb)
        res[f"{b}|baseline"] = {"n": int(len(yb)), "auroc": round(obs, 4),
                                "ci95": [round(lo, 4), round(hi, 4)]}
        print(f"  baseline  HR vs HF  n={len(yb):<5} AUROC={obs:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
        md.append(f"| {b} | baseline (HR vs HF) | {len(yb)} | {obs:.3f} | [{lo:.3f}, {hi:.3f}] |")

        # ---- eval 2: Phase 2, per chain x round, then pooled
        cells = {}
        pooled_y, pooled_s = [], []
        for chain in CHAINS:
            for rnd in ROUNDS:
                ar = [r for r in jl(REPO_ROOT / "data" / "laundered" / "v1_minimal" / "ar" / b /
                                    chain / f"r{rnd}" / "launder.jsonl")
                      if r.get("status") == "accepted"]
                af = jl(REPO_ROOT / "data" / "preserved" / "v1_minimal" / SRC / b /
                        chain / f"r{rnd}" / "preserved.jsonl")
                if not ar or not af:
                    continue
                ar, af = balanced(ar, af)
                Xp, keep = feats([text_of(r) for r in ar] + [text_of(r) for r in af])
                yp = np.r_[np.zeros(len(ar)), np.ones(len(af))][keep]
                sp = probe.predict_proba(Xp)[:, 1]
                cells[f"{chain}|r{rnd}"] = {"n": int(len(yp)),
                                            "auroc": round(float(roc_auc_score(yp, sp)), 4)}
                pooled_y.append(yp); pooled_s.append(sp)

        if pooled_y:
            yp = np.concatenate(pooled_y); sp = np.concatenate(pooled_s)
            obs, lo, hi = auroc_ci(yp, sp)
            res[f"{b}|phase2"] = {"n": int(len(yp)), "auroc": round(obs, 4),
                                  "ci95": [round(lo, 4), round(hi, 4)], "cells": cells}
            print(f"  phase 2   AR vs AF  n={len(yp):<5} AUROC={obs:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
            md.append(f"| {b} | Phase 2 (AR vs AF) | {len(yp)} | {obs:.3f} | [{lo:.3f}, {hi:.3f}] |")

            base = res[f"{b}|baseline"]["auroc"]
            drop = base - obs
            res[f"{b}|drop"] = round(drop, 4)
            print(f"  -> the nine features lose {drop:+.4f} AUROC under register control", flush=True)
        else:
            print(f"  phase 2: no AR/AF on disk for {b} (regenerating?)", flush=True)

    if not res:
        print("nothing computed", file=sys.stderr)
        return 1

    md += ["", "## Reading", "",
           "The probe sees no laundered text in training, so if it reproduces the human baseline",
           "and then collapses on the Phase-2 pair, the nine features carry the channel the",
           "transformers ride, and register matching destroys it. Compare each row against the",
           "transformer AUROC on the same pair, not against 0.50.", ""]
    (OUT / "style_sufficiency.json").write_text(json.dumps(res, indent=1))
    (OUT / "STYLE_SUFFICIENCY.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT / 'style_sufficiency.json'}\n[written] {OUT / 'STYLE_SUFFICIENCY.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
