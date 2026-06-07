"""T16a: per-document linguistic feature extraction, v5.

Extracts stylistic + contextual features for every condition along the
laundering pipeline, lineage-tracked by `claim_id`:

    HF  (human-fake source)
    HR  (human-real reference)
    V0  (AI-fake, the laundering input)
    L   (laundered: chain in {cf,pm,wf} x round in {1,2,3} x prompt in {v1,v2})

For a deterministic sample of claim_ids per (benchmark, v0_source), every
condition in the lineage is extracted, so 82_linguistic_analysis.py can
join on claim_id and trace per-article drift V0 -> R1 -> R2 -> R3.

Features per doc
----------------
  Length     : n_tokens, n_sents, avg_sent_len
  Lexical    : ttr (type-token ratio)
  Syntactic  : noun/verb/adj/adv/pron/det %  ; dep_dist (mean dependency arc)
  Punctuation: excl/question/comma/caps per 1k tokens
  Affective  : profanity/hedge/certainty per 1k ; VADER compound/pos/neg
  Contextual : content_lemmas (set), entities (set "text::LABEL")

Output
------
  data/analysis/linguistic/features_v5.csv  -- one row per doc.

Usage
-----
    python scripts/81_linguistic_features.py
        # all 3 benchmarks, default N=150 claims per (benchmark, v0_source)

    python scripts/81_linguistic_features.py --benchmarks welfake --sample 80
        # quick subset
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "analysis" / "linguistic"
OUT.mkdir(parents=True, exist_ok=True)

V0_SOURCES = ["anchor", "gpt", "gemini"]
V1_CHAINS = ["cf", "pm", "wf"]
ROUNDS = [1, 2, 3]
SEED = 42

# Full pipeline: tagger + parser + ner + lemmatizer. The lemmatizer is
# required for content_lemmas; disabling it silently empties that field.
nlp = spacy.load("en_core_web_sm")
nlp.max_length = 2_000_000
vader = SentimentIntensityAnalyzer()


PROFANITY = {
    "fuck", "fucking", "fucked", "fucker", "shit", "shitty", "bullshit",
    "damn", "damned", "hell", "ass", "asshole", "bitch", "crap",
    "bastard", "piss", "pissed", "dick", "cock", "pussy", "douche",
}
HEDGES = {
    "may", "might", "could", "perhaps", "possibly", "possible",
    "suggest", "suggests", "suggested", "seem", "seems", "seemed",
    "appear", "appears", "likely", "apparently", "probably",
    "somewhat", "roughly", "approximately", "arguably",
}
CERTAIN = {
    "clearly", "obviously", "definitely", "certainly", "undoubtedly",
    "absolutely", "surely", "indeed", "unquestionably", "plainly",
    "irrefutably", "inevitably",
}


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _doc_text(rec: dict) -> str:
    title = (rec.get("title") or "").strip()
    body = (rec.get("body") or rec.get("text") or "").strip()
    return (title + "\n\n" + body).strip()


def extract(text: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    text = text[:30_000]
    doc = nlp(text)
    tokens = [t for t in doc if not t.is_space]
    if not tokens:
        return None
    words = [t for t in tokens if t.is_alpha]
    n_tok = len(tokens)
    n_words = max(len(words), 1)
    sents = list(doc.sents) or [doc]
    n_sent = len(sents)

    pos_counts = Counter(t.pos_ for t in tokens)

    non_root = [t for t in doc if t.head is not t]
    dd = (sum(abs(t.i - t.head.i) for t in non_root) / len(non_root)) if non_root else 0.0

    content_lemmas = {
        t.lemma_.lower()
        for t in tokens
        if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
        and not t.is_stop
        and len(t.lemma_) > 2
        and t.lemma_.isalpha()
    }
    entities = {
        f"{e.text.lower().strip()}::{e.label_}"
        for e in doc.ents
        if e.label_ in {"PERSON", "ORG", "GPE", "LOC", "DATE", "EVENT", "PRODUCT"}
        and e.text.strip()
    }

    excl = text.count("!")
    question = text.count("?")
    commas = text.count(",")
    caps = sum(1 for w in words if len(w.text) >= 3 and w.text.isupper())
    ttr = len({w.text.lower() for w in words}) / n_words

    lw = [w.text.lower() for w in words]
    profanity = sum(1 for w in lw if w in PROFANITY)
    hedges = sum(1 for w in lw if w in HEDGES)
    certain = sum(1 for w in lw if w in CERTAIN)

    s = vader.polarity_scores(text[:5000])

    return {
        "n_tokens": n_tok,
        "n_sents": n_sent,
        "avg_sent_len": n_tok / n_sent,
        "ttr": ttr,
        "noun_pct": 100 * pos_counts.get("NOUN", 0) / n_tok,
        "verb_pct": 100 * pos_counts.get("VERB", 0) / n_tok,
        "adj_pct": 100 * pos_counts.get("ADJ", 0) / n_tok,
        "adv_pct": 100 * pos_counts.get("ADV", 0) / n_tok,
        "pron_pct": 100 * pos_counts.get("PRON", 0) / n_tok,
        "det_pct": 100 * pos_counts.get("DET", 0) / n_tok,
        "dep_dist": dd,
        "excl_per_1k": 1000 * excl / n_tok,
        "q_per_1k": 1000 * question / n_tok,
        "comma_per_1k": 1000 * commas / n_tok,
        "caps_per_1k": 1000 * caps / n_tok,
        "profanity_per_1k": 1000 * profanity / n_tok,
        "hedge_per_1k": 1000 * hedges / n_tok,
        "certain_per_1k": 1000 * certain / n_tok,
        "vader_compound": s["compound"],
        "vader_pos": s["pos"],
        "vader_neg": s["neg"],
        "content_lemmas": "|".join(sorted(content_lemmas)),
        "entities": "|".join(sorted(entities)),
    }


def _index_by_claim(records: list[dict]) -> dict[str, dict]:
    """Map claim_id -> record. On collision keeps the first accepted record."""
    idx: dict[str, dict] = {}
    for r in records:
        if r.get("status") and r["status"] != "accepted":
            continue
        cid = r.get("claim_id")
        if cid and cid not in idx:
            idx[cid] = r
    return idx


def process_benchmark(benchmark: str, sample_n: int, rows: list[dict]) -> None:
    started = time.time()
    print(f"== {benchmark} ==", flush=True)

    # HF / HR source pool.
    src = _load_jsonl(DATA / "sources" / benchmark / "articles.jsonl")
    hf_by_id = {r["id"]: r for r in src if int(r["label"]) == 1}
    hr_pool = [r for r in src if int(r["label"]) == 0]

    # HR reference sample (no lineage).
    rng = random.Random(SEED)
    hr_sample = rng.sample(hr_pool, min(sample_n, len(hr_pool)))
    for r in hr_sample:
        feats = extract(_doc_text(r))
        if feats:
            rows.append({
                "benchmark": benchmark, "v0_source": "none", "prompt": "none",
                "condition": "HR", "chain": "none", "round": 0,
                "claim_id": r["id"], "doc_id": r["id"], "parent_id": "",
                **feats,
            })
    print(f"  HR  {len(hr_sample)} docs", flush=True)

    hf_done: set[str] = set()
    total = 0

    for v0_source in V0_SOURCES:
        v0_recs = _load_jsonl(DATA / "v0" / v0_source / benchmark / "af.jsonl")
        v0_idx = _index_by_claim(v0_recs)
        if not v0_idx:
            print(f"  [{v0_source}] no V0 records, skipping", flush=True)
            continue

        # Deterministic claim sample for this (benchmark, v0_source).
        claims = sorted(v0_idx.keys())
        rng = random.Random(SEED)
        rng.shuffle(claims)
        sample_claims = claims[:sample_n]

        # Pre-load laundered indices for all cells this v0_source feeds.
        laundered_idx: dict[tuple, dict[str, dict]] = {}
        for prompt, chains in (("v1_minimal", V1_CHAINS), ("v2_preservation", ["cf"])):
            for chain in chains:
                for rd in ROUNDS:
                    path = (DATA / "laundered" / prompt / v0_source / benchmark /
                            chain / f"r{rd}" / "launder.jsonl")
                    laundered_idx[(prompt, chain, rd)] = _index_by_claim(_load_jsonl(path))

        for cid in sample_claims:
            # HF for this claim (extracted once across all v0_sources).
            if cid in hf_by_id and cid not in hf_done:
                feats = extract(_doc_text(hf_by_id[cid]))
                if feats:
                    rows.append({
                        "benchmark": benchmark, "v0_source": "none", "prompt": "none",
                        "condition": "HF", "chain": "none", "round": 0,
                        "claim_id": cid, "doc_id": cid, "parent_id": "",
                        **feats,
                    })
                hf_done.add(cid)

            # V0 for this (claim, v0_source).
            v0_rec = v0_idx[cid]
            feats = extract(_doc_text(v0_rec))
            if feats:
                rows.append({
                    "benchmark": benchmark, "v0_source": v0_source, "prompt": "none",
                    "condition": "V0", "chain": "none", "round": 0,
                    "claim_id": cid, "doc_id": v0_rec.get("id", ""),
                    "parent_id": v0_rec.get("parent_id", ""),
                    **feats,
                })
                total += 1

            # Laundered conditions.
            for (prompt, chain, rd), idx in laundered_idx.items():
                rec = idx.get(cid)
                if rec is None:
                    continue
                feats = extract(_doc_text(rec))
                if feats:
                    rows.append({
                        "benchmark": benchmark, "v0_source": v0_source, "prompt": prompt,
                        "condition": "L", "chain": chain, "round": rd,
                        "claim_id": cid, "doc_id": rec.get("id", ""),
                        "parent_id": rec.get("parent_id", ""),
                        **feats,
                    })
                    total += 1

            if total % 500 == 0 and total:
                print(f"  ... {total} laundered/V0 docs ({time.time()-started:.0f}s)", flush=True)

        print(f"  [{v0_source}] {len(sample_claims)} claims processed", flush=True)

    print(f"  {benchmark} done: {time.time()-started:.0f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--benchmarks", nargs="+", default=["welfake", "gossipcop", "ifnd"])
    parser.add_argument("--sample", type=int, default=150,
                        help="Claim sample size per (benchmark, v0_source). Default 150.")
    args = parser.parse_args()

    rows: list[dict] = []
    t0 = time.time()
    for b in args.benchmarks:
        process_benchmark(b, args.sample, rows)

    df = pd.DataFrame(rows)
    out = OUT / "features_v5.csv"
    df.to_csv(out, index=False)
    print(f"\nWROTE {out}  ({len(df)} rows, {time.time()-t0:.0f}s total)")
    # Quick condition tally.
    if not df.empty:
        tally = df.groupby(["condition", "chain", "round"]).size()
        print("\nCondition tally:")
        print(tally.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
