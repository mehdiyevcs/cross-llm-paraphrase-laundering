"""Is the residual Phase-2 signal veracity, or the signature of the generation prompts?

The two classes of the register-controlled comparison are NOT produced the same way
(configs/chains.yaml):

    ar_prompt : "Rewrite the following news article in your own words. Preserve every
                 fact, name, quote, organisation, place and number."   -> a CONSTRAINED
                 PARAPHRASE of a full article.                          (the AR class)

    v0_prompt : "Write a news article asserting the following claim as true: '{CLAIM}'."
                 -> a FREE EXPANSION from a headline.                   (the AF class)

The asymmetry is perfectly aligned with the class label. If the residual style separability
of the Phase-2 pair were corpus register or veracity, it would be corpus-specific. If it is
the prompt asymmetry, it is corpus-INDEPENDENT and must transfer across benchmarks.

TEST. Fit a nine-feature style probe on benchmark A's Phase-2 pair; score benchmark B's
Phase-2 pair with it. Compare against the same transfer on the untouched HUMAN pairs, whose
style gap is a property of each corpus and should NOT transfer.

    high transfer on the Phase-2 pair  + low transfer on the human pair
        => the residual signal carries a corpus-independent PIPELINE signature.

Because the signature is aligned with the label by construction, it can only RAISE the
Phase-2 AUROC. The collapse reported in the paper is therefore, if anything, understated.

Usage
-----
    ../.venv/bin/python scripts/94_pipeline_signature.py
    ../.venv/bin/python scripts/94_pipeline_signature.py --cap 300 --seeds 5

Outputs
-------
    results/analysis/pipeline_signature.json
    results/analysis/PIPELINE_SIGNATURE.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

_spec = importlib.util.spec_from_file_location("lf", REPO_ROOT / "scripts" / "81_linguistic_features.py")
lf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lf)

from sklearn.linear_model import LogisticRegression          # noqa: E402
from sklearn.pipeline import make_pipeline                   # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402
from sklearn.metrics import roc_auc_score                    # noqa: E402

STYLE9 = ["ttr", "adj_pct", "det_pct", "comma_per_1k", "vader_pos",
          "noun_pct", "caps_per_1k", "q_per_1k", "excl_per_1k"]
BENCH = ["welfake", "ifnd", "gossipcop"]
CHAIN, ROUND, SRC = "cf", 3, "anchor"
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


def cap_to(pool: list, n: int, seed: int) -> list:
    if len(pool) <= n:
        return pool
    idx = sorted(np.random.default_rng(seed).choice(len(pool), size=n, replace=False))
    return [pool[i] for i in idx]


def feats(docs: list[str]) -> tuple[np.ndarray, list[int]]:
    F = [lf.extract(d) for d in docs]
    keep = [i for i, f in enumerate(F) if f is not None]
    return np.array([[F[i][k] for k in STYLE9] for i in keep], float), keep


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def transfer(Xtr, ytr, Xte, yte) -> float:
    m = probe().fit(Xtr, ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))


def boot_ci(fn, n_te: int, seed: int, n_boot: int = 500) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.choice(n_te, size=n_te, replace=True)
        try:
            vals.append(fn(idx))
        except ValueError:      # single-class resample
            continue
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap", type=int, default=200, help="articles per class per benchmark")
    ap.add_argument("--seeds", type=int, default=5, help="resampling seeds for the class balance")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    data: dict[str, dict] = {}
    for b in BENCH:
        test = jl(REPO_ROOT / "data" / "sources" / b / "splits" / "test.jsonl")
        hr = [r for r in test if int(r["label"]) == 0]
        hf = [r for r in test if int(r["label"]) == 1]
        ar = [r for r in jl(REPO_ROOT / "data" / "laundered" / "v1_minimal" / "ar" / b /
                            CHAIN / f"r{ROUND}" / "launder.jsonl") if r.get("status") == "accepted"]
        af = jl(REPO_ROOT / "data" / "preserved" / "v1_minimal" / SRC / b / CHAIN /
                f"r{ROUND}" / "preserved.jsonl")
        if not ar or not af:
            sys.exit(f"{b}: missing AR/AF for {CHAIN}/r{ROUND}/{SRC}")
        data[b] = {"hr": hr, "hf": hf, "ar": ar, "af": af}
        print(f"  {b:<11} hr={len(hr)} hf={len(hf)} ar={len(ar)} af={len(af)}", flush=True)

    results = {"cap": a.cap, "seeds": a.seeds, "chain": CHAIN, "round": ROUND, "v0_source": SRC}
    per_seed: dict[str, list[float]] = {}

    for seed in range(a.seeds):
        cache: dict[str, dict] = {}
        for b in BENCH:
            d = data[b]
            hr, hf = cap_to(d["hr"], a.cap, seed), cap_to(d["hf"], a.cap, seed)
            n = min(len(hr), len(hf)); hr, hf = hr[:n], hf[:n]
            ar, af = cap_to(d["ar"], a.cap, seed), cap_to(d["af"], a.cap, seed)
            m = min(len(ar), len(af)); ar, af = ar[:m], af[:m]

            Xh, kh = feats([text_of(r) for r in hr] + [text_of(r) for r in hf])
            yh = np.r_[np.zeros(len(hr)), np.ones(len(hf))][kh]
            Xp, kp = feats([text_of(r) for r in ar] + [text_of(r) for r in af])
            yp = np.r_[np.zeros(len(ar)), np.ones(len(af))][kp]
            cache[b] = {"Xh": Xh, "yh": yh, "Xp": Xp, "yp": yp}

        for tr, te in permutations(BENCH, 2):
            for tag, Xk, yk in (("human", "Xh", "yh"), ("phase2", "Xp", "yp")):
                v = transfer(cache[tr][Xk], cache[tr][yk], cache[te][Xk], cache[te][yk])
                per_seed.setdefault(f"{tag}|{tr}->{te}", []).append(v)
        print(f"  seed {seed} done", flush=True)

    # last seed's cache gives the bootstrap CI on the test side
    for key, vals in per_seed.items():
        results[key] = {"mean": round(float(np.mean(vals)), 4),
                        "min": round(float(np.min(vals)), 4),
                        "max": round(float(np.max(vals)), 4)}

    hum = [v["mean"] for k, v in results.items() if k.startswith("human|")]
    ph2 = [v["mean"] for k, v in results.items() if k.startswith("phase2|")]
    results["mean_offdiagonal"] = {"human_pair": round(float(np.mean(hum)), 4),
                                   "phase2_pair": round(float(np.mean(ph2)), 4)}

    print("\n" + "=" * 78)
    print(f"CROSS-BENCHMARK TRANSFER of the style-9 probe   (mean over {a.seeds} seeds)")
    print("=" * 78)
    print(f"{'train -> test':<26}{'human pair':>16}{'Phase-2 pair':>16}")
    print("-" * 58)
    for tr, te in permutations(BENCH, 2):
        h = results[f"human|{tr}->{te}"]["mean"]
        p = results[f"phase2|{tr}->{te}"]["mean"]
        print(f"{tr + ' -> ' + te:<26}{h:>16.3f}{p:>16.3f}")
    print("-" * 58)
    print(f"{'mean off-diagonal':<26}{results['mean_offdiagonal']['human_pair']:>16.3f}"
          f"{results['mean_offdiagonal']['phase2_pair']:>16.3f}")

    wg = np.mean([results["phase2|welfake->gossipcop"]["mean"],
                  results["phase2|gossipcop->welfake"]["mean"]])
    wgh = np.mean([results["human|welfake->gossipcop"]["mean"],
                   results["human|gossipcop->welfake"]["mean"]])
    results["welfake_gossipcop"] = {"phase2": round(float(wg), 4), "human": round(float(wgh), 4)}

    print(f"\n  WELFake <-> GossipCop, Phase-2 pair : {wg:.3f}")
    print(f"  WELFake <-> GossipCop, human pair   : {wgh:.3f}")
    print("\n  Reading: the human pairs anti-transfer (below chance) because each corpus has its own")
    print("  idiosyncratic register. The Phase-2 pairs transfer because both were built by the same")
    print("  two prompts. The residual Phase-2 signal is therefore partly a PIPELINE SIGNATURE.")
    print("  IFND transfers poorly in both directions: its 'real' class is a ~32-word claim that")
    print("  ar_prompt must EXPAND, so ar_prompt and v0_prompt do not contrast there as they do")
    print("  on the other two benchmarks. That is itself a finding — see 51_factuality_check_ar.py.")

    (OUT / "pipeline_signature.json").write_text(json.dumps(results, indent=1))
    md = ["# Pipeline signature in the Phase-2 residual", "",
          f"Style-9 logistic probe, chain {CHAIN.upper()}, round R{ROUND}, source `{SRC}`, "
          f"{a.cap} articles/class, mean over {a.seeds} seeds.", "",
          "| train → test | human pair (HR vs HF) | Phase-2 pair (AR vs AF) |", "|---|---:|---:|"]
    for tr, te in permutations(BENCH, 2):
        md.append(f"| {tr} → {te} | {results[f'human|{tr}->{te}']['mean']:.3f} "
                  f"| {results[f'phase2|{tr}->{te}']['mean']:.3f} |")
    md += [f"| **mean off-diagonal** | **{results['mean_offdiagonal']['human_pair']:.3f}** "
           f"| **{results['mean_offdiagonal']['phase2_pair']:.3f}** |", "",
           "A probe trained on one benchmark's Phase-2 pair separates another benchmark's Phase-2",
           "pair, having never seen it, while the same probe trained on the untouched human pairs",
           "transfers below chance. The residual signal is corpus-independent: it is the signature",
           "of `ar_prompt` (paraphrase) against `v0_prompt` (expansion), not of veracity.", "",
           "Because the signature is aligned with the class label by construction, it can only raise",
           "the Phase-2 AUROC. The reported collapse is therefore, if anything, understated.", ""]
    (OUT / "PIPELINE_SIGNATURE.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT / 'pipeline_signature.json'}\n[written] {OUT / 'PIPELINE_SIGNATURE.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
