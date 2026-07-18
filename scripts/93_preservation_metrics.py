"""Model-independent preservation metrics: BERTScore F1 and bidirectional NLI entailment.

Answers Reviewer 2, Comment 3, part (c). The paper's only preservation evidence is a
named-entity Jaccard overlap (Section 5.3) plus the dual-LLM factuality judge. Both are
open to the objection that they are the same kind of thing as the pipeline being audited.
These two metrics need no judge and no annotator, and can be computed over the whole
preserved corpus.

  BERTScore F1   -- token-level semantic similarity between source and laundered article
                    (Zhang et al., ICLR 2020). Reported with the model and layer pinned,
                    because BERTScore is not comparable across configurations.

  Bidirectional NLI entailment -- P(source entails laundered) and P(laundered entails
                    source), from an off-the-shelf MNLI model. Meaning preservation
                    requires BOTH directions: one-way entailment is satisfied by a
                    laundered article that merely drops content, and the reverse by one
                    that adds unsupported claims. We report both and their minimum.

Documents are long, so NLI is applied sentence-window-wise: each laundered sentence is
scored against the most similar source sentence window, and the article-level score is the
mean over sentences. This is the standard SummaC-style decomposition; a single 512-token
NLI pass over a 500-word article measures almost nothing.

Usage
-----
    ../.venv/bin/python scripts/93_preservation_metrics.py --limit 50        # smoke
    ../.venv/bin/python scripts/93_preservation_metrics.py --benchmarks welfake
    ../.venv/bin/python scripts/93_preservation_metrics.py                   # all, slow

First run downloads ~1.4 GB of weights. Use --device cuda on Colab.

Outputs
-------
    results/analysis/preservation_metrics.json
    results/analysis/PRESERVATION_METRICS.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "analysis"

BENCH = ["welfake", "ifnd", "gossipcop"]
CHAINS = ("cf", "pm", "wf")
ROUNDS = (2, 3)
SRC = "anchor"
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def jl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def text_of(r: dict) -> str:
    t = (r.get("title") or "").strip()
    b = (r.get("text") or r.get("body") or "").strip()
    return f"{t}\n\n{b}" if (t and b) else (b or t)


def sentences(text: str, min_words: int = 4) -> list[str]:
    out = [s.strip() for s in SENT_RE.split(text.replace("\n", " ")) if s.strip()]
    return [s for s in out if len(s.split()) >= min_words] or ([text[:400]] if text else [])


def build_pairs(bench: str, limit: int | None) -> list[tuple[str, str, str]]:
    """(kind, source_text, laundered_text). Sources: V0 for AF, HR article for AR."""
    pairs: list[tuple[str, str, str]] = []

    # preserved.jsonl carries claim_id (the seed article id); parent_id is the PREVIOUS
    # laundering round, not the V0 article. Link AF -> V0 by claim_id.
    v0 = {str(r["claim_id"]): text_of(r) for r in
          jl(REPO_ROOT / "data" / "v0" / SRC / bench / "af.jsonl")
          if r.get("claim_id")}
    # AR records carry claim_id = the human-real source article id.
    hr = {str(r["id"]): text_of(r) for r in
          jl(REPO_ROOT / "data" / "sources" / bench / "splits" / "test.jsonl")
          if int(r["label"]) == 0}

    for chain in CHAINS:
        for rnd in ROUNDS:
            for rec in jl(REPO_ROOT / "data" / "preserved" / "v1_minimal" / SRC / bench /
                          chain / f"r{rnd}" / "preserved.jsonl"):
                src = v0.get(str(rec.get("claim_id", "")))
                if src:
                    pairs.append(("AF", src, text_of(rec)))
            for rec in jl(REPO_ROOT / "data" / "laundered" / "v1_minimal" / "ar" / bench /
                          chain / f"r{rnd}" / "launder.jsonl"):
                if rec.get("status") != "accepted":
                    continue
                src = hr.get(str(rec.get("claim_id", "")))
                if src:
                    pairs.append(("AR", src, text_of(rec)))

    if limit:
        rng = np.random.default_rng(42)
        sel = []
        for kind in ("AF", "AR"):
            sub = [p for p in pairs if p[0] == kind]
            if not sub:
                continue
            idx = rng.choice(len(sub), size=min(limit, len(sub)), replace=False)
            sel.extend(sub[i] for i in sorted(idx))
        pairs = sel
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmarks", nargs="+", default=BENCH)
    ap.add_argument("--limit", type=int, default=None, help="pairs per class per benchmark")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    ap.add_argument("--bertscore-model", default="roberta-large")
    ap.add_argument("--nli-model", default="roberta-large-mnli")
    ap.add_argument("--skip-nli", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    from bert_score import BERTScorer
    scorer = BERTScorer(model_type=a.bertscore_model, lang="en", rescale_with_baseline=False,
                        device=device)

    nli = None
    if not a.skip_nli:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.nli_model)
        mdl = AutoModelForSequenceClassification.from_pretrained(a.nli_model).to(device).eval()
        ent_idx = [i for i, l in mdl.config.id2label.items()
                   if l.upper().startswith("ENTAIL")][0]
        nli = (tok, mdl, ent_idx)

    def entail(premises: list[str], hypotheses: list[str]) -> np.ndarray:
        tok, mdl, ei = nli
        outs = []
        for s in range(0, len(premises), 16):
            enc = tok(premises[s:s + 16], hypotheses[s:s + 16], truncation=True,
                      max_length=256, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                p = mdl(**enc).logits.softmax(-1)[:, ei]
            outs.append(p.cpu().numpy())
        return np.concatenate(outs) if outs else np.array([])

    def doc_entailment(src: str, tgt: str) -> float:
        """Mean over target sentences of max entailment from any source sentence."""
        S, T = sentences(src)[:40], sentences(tgt)[:40]
        if not S or not T:
            return float("nan")
        best = []
        for t in T:
            probs = entail(S, [t] * len(S))
            best.append(float(probs.max()) if probs.size else float("nan"))
        return float(np.nanmean(best))

    res: dict = {"bertscore_model": a.bertscore_model,
                 "nli_model": None if a.skip_nli else a.nli_model}

    for bench in a.benchmarks:
        pairs = build_pairs(bench, a.limit)
        if not pairs:
            print(f"[{bench}] no pairs found; skipping", file=sys.stderr)
            continue
        print(f"\n[{bench}] {len(pairs)} pairs "
              f"(AF={sum(1 for p in pairs if p[0]=='AF')}, AR={sum(1 for p in pairs if p[0]=='AR')})",
              flush=True)

        for kind in ("AF", "AR"):
            sub = [p for p in pairs if p[0] == kind]
            if not sub:
                continue
            srcs = [p[1] for p in sub]
            tgts = [p[2] for p in sub]
            _, _, f1 = scorer.score(tgts, srcs, batch_size=16)
            f1 = f1.numpy()
            row = {"n": len(sub),
                   "bertscore_f1_mean": round(float(f1.mean()), 4),
                   "bertscore_f1_p05": round(float(np.percentile(f1, 5)), 4)}

            if nli:
                fwd = np.array([doc_entailment(s, t) for s, t in zip(srcs, tgts)])
                bwd = np.array([doc_entailment(t, s) for s, t in zip(srcs, tgts)])
                row.update({
                    "nli_source_entails_laundered": round(float(np.nanmean(fwd)), 4),
                    "nli_laundered_entails_source": round(float(np.nanmean(bwd)), 4),
                    "nli_bidirectional_min": round(float(np.nanmean(np.minimum(fwd, bwd))), 4),
                })
            res[f"{bench}|{kind}"] = row
            print(f"  {kind}: " + "  ".join(f"{k}={v}" for k, v in row.items() if k != "n"),
                  flush=True)

    (OUT / "preservation_metrics.json").write_text(json.dumps(res, indent=1))

    md = ["# Model-independent preservation metrics", "",
          f"BERTScore model `{a.bertscore_model}`; NLI model "
          f"`{res['nli_model'] or 'skipped'}`. AF = laundered fake (source: the V0 article); "
          "AR = laundered real (source: the human-real article).", "",
          "Meaning preservation requires entailment in **both** directions: forward-only is "
          "satisfied by an article that drops content, backward-only by one that adds "
          "unsupported claims. The minimum is the honest summary.", "",
          "| Benchmark | class | n | BERTScore F1 | src⊨laundered | laundered⊨src | min |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for k, v in res.items():
        if "|" not in k:
            continue
        b, kind = k.split("|")
        md.append(f"| {b} | {kind} | {v['n']} | {v['bertscore_f1_mean']:.3f} "
                  f"| {v.get('nli_source_entails_laundered', float('nan')):.3f} "
                  f"| {v.get('nli_laundered_entails_source', float('nan')):.3f} "
                  f"| {v.get('nli_bidirectional_min', float('nan')):.3f} |")
    md += ["", "⚠️ On IFND the AR source is a ~32-word claim that `ar_prompt` must EXPAND into a",
           "~400-word article. Expect `laundered⊨source` to be high (the claim survives) and",
           "`source⊨laundered` to be low (the article asserts much the source never did). That",
           "asymmetry is the fabrication documented in `51_factuality_check_ar.py`, not noise.", ""]
    (OUT / "PRESERVATION_METRICS.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT / 'preservation_metrics.json'}\n[written] {OUT / 'PRESERVATION_METRICS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
