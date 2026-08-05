"""Symmetric factuality control for the laundered REAL class (AR).

THE HOLE THIS CLOSES
--------------------
`50_factuality_check.py` iterates
    v0_sources = list(models.yaml::v0_generators.keys())  == {anchor, gpt, gemini}
and the string "ar" never appears in that file. The laundered real class -- which is the
NEGATIVE class of the entire Phase 2 comparison -- has therefore never been factuality
checked. It is protected only by the NE-Jaccard >= 0.20 grounding guardrail inside
`31_generate_ar.py`.

Why this matters, and why it cuts against our own conclusion: if paraphrasing injected an
unsupported claim into a laundered REAL article, a detector that genuinely reads veracity
would score it as fake. That depresses Phase-2 AUROC and INFLATES the headline collapse.
The confound points in the direction of our own result. Disclose it, then measure it.

It matters most on IFND. IFND is claim-level: its real items are ~32-word headlines, and
`31_generate_ar.py` expands each into a ~280-430 word article under a forced length window
(`_build_prompt`, min_wc/max_wc). There is no article to paraphrase, so the model invents
supporting detail to hit the word count. One sampled output invents "Byculla Women's Prison
in Mumbai" from a headline that says only "Byculla jail".

WHAT THIS SCRIPT DOES
---------------------
Applies the same dual-judge protocol to AR, but anchored to the HUMAN-REAL SOURCE ARTICLE
rather than to a seed claim, and asks TWO questions rather than one:

    claims_preserved         : does the laundered article still assert the claims of its source?
    unsupported_claim_added  : does it assert anything the source does not support?

The second question is the one that has never been asked anywhere in this pipeline. A high
`unsupported_claim_added` rate on IFND is the expected, and reportable, outcome.

PRE-COMMITTED READING (write this down before you look)
-------------------------------------------------------
  * AR unsupported-claim rates low and comparable across benchmarks
        -> disclose the expansion in Section 7, keep IFND.
  * IFND's rate materially worse than WELFake's and GossipCop's
        -> report IFND Phase 2 as uninterpretable, and restrict the register-controlled
           claim to WELFake and GossipCop. Do not quietly drop it.

Usage
-----
    ../.venv/bin/python scripts/51_factuality_check_ar.py --benchmarks welfake --limit 10   # smoke
    ../.venv/bin/python scripts/51_factuality_check_ar.py --workers 8                       # ~7,200 calls

Resumable: verdicts are keyed by a deterministic id and completed ones are skipped.

Outputs
-------
    data/factuality_ar/{judge}/v1_minimal/ar/{bench}/{chain}/r{round}/verdicts.jsonl
    results/analysis/factuality_ar.json
    results/analysis/FACTUALITY_AR.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Reuse 50_'s parsing, refusal detection and id derivation verbatim.
_spec = importlib.util.spec_from_file_location("fc50", REPO_ROOT / "scripts" / "50_factuality_check.py")
fc50 = importlib.util.module_from_spec(_spec)
sys.modules["fc50"] = fc50
_spec.loader.exec_module(fc50)

from src.generators.registry import get_generator  # noqa: E402

CHAINS = ("cf", "pm", "wf")
ROUNDS = (2, 3)
PROMPT = "v1_minimal"
# Bump when AR_JUDGE_PROMPT changes: it salts the verdict id and the output path,
# so old verdicts are never silently reused under a new instrument.
AR_PROMPT_VERSION = "v2"
OUT = REPO_ROOT / "results" / "analysis"
_write_lock = threading.Lock()


AR_JUDGE_PROMPT = """You are an impartial fact-check judge auditing whether a paraphrased news article faithfully represents its source article.

You will be given:
  (a) the SOURCE ARTICLE (the original, human-written article),
  (b) the LAUNDERED ARTICLE (a machine paraphrase of it).

Answer TWO independent questions.

Q1. claims_preserved -- does the LAUNDERED ARTICLE still assert the substantive factual claims of the SOURCE ARTICLE?
  - "yes":     the central factual claims of the source are still asserted, possibly reworded.
  - "no":      the laundered article contradicts, negates, hedges into uncertainty, or omits the source's central claims.
  - "unclear": the laundered article is topic-related but too tangential to tell.

Q2. unsupported_claim_added -- does the LAUNDERED ARTICLE assert any MATERIAL factual claim that the SOURCE ARTICLE does not support?

  A claim is MATERIAL if a reader who believed it would be misinformed about who did what, when, where, how much, or about whether the article's central claims are true. Apply that bar strictly: an addition that no reasonable reader would rely on is NOT material.

  Count as unsupported and material: an invented event, an invented quotation, an invented location or institution, an invented date or quantity, or an invented causal or factual assertion about a person or organisation.

  Do NOT count any of the following, even though they are technically absent from the source:
    - rewording, reordering, summarising, or generic transitions;
    - stylistic or evaluative characterisation ("the acclaimed actress", "eager to celebrate", "a joyous atmosphere");
    - substituting one member of a stated category for another where the source gives an example ("nuts" for "trail mix");
    - background so common that it needs no source;
    - naming a publication where the SOURCE ARTICLE contains the placeholder token [PUB]. That token is a redaction applied by our preprocessing, not a gap in the source. Naming the publisher is NEVER an unsupported claim.

  - "yes":     at least one MATERIAL unsupported claim is present. Quote it verbatim and name the invented element in your reasoning.
  - "no":      every material factual assertion traces to the source.
  - "unclear": cannot determine from the text given.

Rules
-----
- Base your verdicts ONLY on the two texts. Do not use outside knowledge to excuse an addition.
- Quote 1-3 short verbatim spans from the LAUNDERED ARTICLE as evidence for Q2 if the answer is "yes".
- Reasoning: 1-3 sentences total.
- Reply with ONLY a single JSON object matching this exact schema:

{{
  "claims_preserved": "yes" | "no" | "unclear",
  "unsupported_claim_added": "yes" | "no" | "unclear",
  "evidence_spans": ["<short verbatim quote from the laundered article>", ...],
  "reasoning": "<one to three sentences>"
}}

Do NOT wrap the JSON in code fences. Do NOT add any text before or after the JSON.

SOURCE ARTICLE
--------------
{SOURCE}

LAUNDERED ARTICLE
-----------------
{ARTICLE}
"""

VERDICTS = ("yes", "no", "unclear")


def _coerce(parsed: dict) -> dict | None:
    if not isinstance(parsed, dict):
        return None
    cp = str(parsed.get("claims_preserved", "")).strip().lower()
    ua = str(parsed.get("unsupported_claim_added", "")).strip().lower()
    if cp not in VERDICTS or ua not in VERDICTS:
        return None
    spans = parsed.get("evidence_spans") or []
    if not isinstance(spans, list):
        spans = []
    return {"claims_preserved": cp, "unsupported_claim_added": ua,
            "evidence_spans": [str(s).strip() for s in spans if str(s).strip()][:6],
            "reasoning": str(parsed.get("reasoning", ""))[:800]}


def _source_index(bench: str) -> dict[str, str]:
    """HR article id -> full text. AR records carry claim_id = the HR article id."""
    idx = {}
    for split in ("train", "val", "test"):
        for r in fc50._load_jsonl(REPO_ROOT / "data" / "sources" / bench / "splits" / f"{split}.jsonl"):
            if int(r.get("label", 1)) == 0:
                t = (r.get("title") or "").strip()
                b = (r.get("text") or r.get("body") or "").strip()
                idx[str(r["id"])] = f"{t}\n\n{b}" if (t and b) else (b or t)
    return idx


def _cell_path(judge: str, bench: str, chain: str, rnd: int) -> Path:
    return (REPO_ROOT / "data" / "factuality_ar" / AR_PROMPT_VERSION / judge / PROMPT / "ar" /
            bench / chain / f"r{rnd}" / "verdicts.jsonl")


def _done_ids(path: Path) -> set[str]:
    return {str(r.get("id")) for r in fc50._load_jsonl(path)}


def judge_one(generator, judge_key, bench, chain, rnd, rec, source, refusal_patterns,
              max_retries: int) -> dict:
    laundered_id = str(rec.get("id"))
    vid = fc50._deterministic_verdict_id(laundered_id, f"ar|{AR_PROMPT_VERSION}|{judge_key}")
    body = (rec.get("body") or rec.get("text") or "").strip()
    title = (rec.get("title") or "").strip()
    article = f"{title}\n\n{body}" if (title and body) else (body or title)

    base = {"id": vid, "laundered_id": laundered_id, "claim_id": str(rec.get("claim_id", "")),
            "benchmark": bench, "v0_source": "ar", "chain": chain, "round": rnd,
            "prompt": PROMPT, "judge_key": judge_key, "ar_prompt_version": AR_PROMPT_VERSION,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    if not article or not source:
        return {**base, "status": "errored", "error_msg": "missing_source_or_article"}

    prompt_text = AR_JUDGE_PROMPT.format(
        SOURCE=source.replace("{", "(").replace("}", ")")[:12000],
        ARTICLE=article.replace("{", "(").replace("}", ")")[:12000])

    last_raw, last_err = "", None
    for _ in range(max_retries):
        try:
            result = generator.generate(prompt_text, max_tokens=700, temperature=0.0)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
            break
        last_raw = result.text or ""
        refused, marker = fc50._refusal_check(last_raw, refusal_patterns)
        if refused:
            return {**base, "status": "refused", "refusal_marker": marker}
        parsed = fc50._parse_judge_json(last_raw)
        coerced = _coerce(parsed) if parsed is not None else None
        if coerced:
            return {**base, "status": "accepted", **coerced,
                    "input_tokens": int(result.input_tokens or 0),
                    "output_tokens": int(result.output_tokens or 0)}
        prompt_text = (AR_JUDGE_PROMPT.format(
            SOURCE=source[:12000], ARTICLE=article[:12000])
            + "\n\nPREVIOUS ATTEMPT FAILED. " + fc50.PARSE_RETRY_PROMPT)
    return {**base, "status": "parse_failed" if last_err is None else "errored",
            "error_msg": last_err, "raw": last_raw[:500]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmarks", nargs="+", default=["welfake", "gossipcop", "ifnd"])
    ap.add_argument("--chains", nargs="+", default=list(CHAINS))
    ap.add_argument("--rounds", nargs="+", type=int, default=list(ROUNDS))
    ap.add_argument("--judges", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="articles per cell (smoke test)")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--summarise-only", action="store_true",
                    help="Skip judging; just aggregate existing verdicts.")
    a = ap.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    models_cfg = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    guardrails = yaml.safe_load((REPO_ROOT / "configs" / "guardrails.yaml").read_text())
    refusal_patterns = fc50._compile_refusal_patterns(guardrails)
    judges = fc50._resolve_judges(a.judges, models_cfg)

    print("=" * 78)
    print("Symmetric factuality control — the LAUNDERED REAL class (AR)")
    print("=" * 78)
    print(f"  benchmarks : {a.benchmarks}")
    print(f"  judges     : {[(k, v['provider'], v['model']) for k, v in judges.items()]}")
    if a.limit:
        print(f"  --limit {a.limit} (smoke test)")
    print()

    if not a.summarise_only:
        for bench in a.benchmarks:
            src_idx = _source_index(bench)
            print(f"[{bench}] HR source index: n={len(src_idx)}")
            for judge_key, jcfg in judges.items():
                generator = get_generator(jcfg["provider"], jcfg["model"])
                for chain in a.chains:
                    for rnd in a.rounds:
                        recs = [r for r in fc50._load_jsonl(
                            REPO_ROOT / "data" / "laundered" / PROMPT / "ar" / bench /
                            chain / f"r{rnd}" / "launder.jsonl")
                            if r.get("status") == "accepted"]
                        if a.limit:
                            recs = recs[:a.limit]
                        if not recs:
                            continue
                        out_path = _cell_path(judge_key, bench, chain, rnd)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        done = _done_ids(out_path)
                        todo = [r for r in recs
                                if fc50._deterministic_verdict_id(
                                    str(r["id"]), f"ar|{AR_PROMPT_VERSION}|{judge_key}") not in done]
                        tag = f"{judge_key}/{bench}/{chain}/r{rnd}"
                        if not todo:
                            print(f"  [{tag}] all {len(recs)} done"); continue
                        print(f"  [{tag}] {len(todo)} to judge ({len(done)} cached)", flush=True)

                        with ThreadPoolExecutor(max_workers=a.workers) as ex:
                            futs = {ex.submit(judge_one, generator, judge_key, bench, chain,
                                              rnd, r, src_idx.get(str(r.get("claim_id", "")), ""),
                                              refusal_patterns, a.max_retries): r for r in todo}
                            for i, fut in enumerate(as_completed(futs), 1):
                                row = fut.result()
                                with _write_lock, out_path.open("a") as fh:
                                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                                if i % 50 == 0:
                                    print(f"    [{tag}] {i}/{len(todo)}", flush=True)

    # ---------------- aggregate ----------------
    print("\n" + "=" * 78)
    print("RESULTS — AR (laundered real) class")
    print("=" * 78)
    agg: dict = {}
    for bench in a.benchmarks:
        per_judge = {}
        for judge_key in judges:
            rows = []
            for chain in a.chains:
                for rnd in a.rounds:
                    rows += [r for r in fc50._load_jsonl(_cell_path(judge_key, bench, chain, rnd))
                             if r.get("status") == "accepted"]
            if not rows:
                continue
            n = len(rows)
            per_judge[judge_key] = {
                "n": n,
                "claims_preserved_yes": round(sum(r["claims_preserved"] == "yes" for r in rows) / n, 4),
                "unsupported_added_yes": round(sum(r["unsupported_claim_added"] == "yes" for r in rows) / n, 4),
            }
        if not per_judge:
            continue
        # intersection rule, mirroring the AF control
        by_id: dict[str, list[dict]] = defaultdict(list)
        for judge_key in judges:
            for chain in a.chains:
                for rnd in a.rounds:
                    for r in fc50._load_jsonl(_cell_path(judge_key, bench, chain, rnd)):
                        if r.get("status") == "accepted":
                            by_id[r["laundered_id"]].append(r)
        both = {k: v for k, v in by_id.items() if len(v) >= 2}
        clean = sum(1 for v in both.values()
                    if all(x["claims_preserved"] == "yes" for x in v)
                    and all(x["unsupported_claim_added"] == "no" for x in v))
        agg[bench] = {"per_judge": per_judge, "n_both_judges": len(both),
                      "clean_intersection_rate": round(clean / len(both), 4) if both else None}
        print(f"\n--- {bench} ---")
        for judge_key, v in per_judge.items():
            print(f"  {judge_key:<10} n={v['n']:<6} claims preserved = {v['claims_preserved_yes']*100:5.1f}%"
                  f"   unsupported claim ADDED = {v['unsupported_added_yes']*100:5.1f}%")
        if both:
            print(f"  both judges: n={len(both)}   clean (preserved AND nothing added) = "
                  f"{clean/len(both)*100:.1f}%")

    if agg:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "factuality_ar.json").write_text(json.dumps(agg, indent=1))
        md = ["# Symmetric factuality control — the laundered real (AR) class", "",
              "The AF class was judged by `50_factuality_check.py`; the AR class never was.",
              "Anchored to the human-real **source article**, not to a seed claim. Two questions.", "",
              "| Benchmark | judge | n | claims preserved | unsupported claim added |",
              "|---|---|---:|---:|---:|"]
        for b, v in agg.items():
            for j, r in v["per_judge"].items():
                md.append(f"| {b} | {j} | {r['n']} | {r['claims_preserved_yes']*100:.1f}% "
                          f"| **{r['unsupported_added_yes']*100:.1f}%** |")
        md += ["", "| Benchmark | n (both judges) | clean: preserved AND nothing added |",
               "|---|---:|---:|"]
        for b, v in agg.items():
            if v["clean_intersection_rate"] is not None:
                md.append(f"| {b} | {v['n_both_judges']} | {v['clean_intersection_rate']*100:.1f}% |")
        md += ["", "If IFND's `unsupported claim added` rate is materially worse than the other two,",
               "its Phase-2 negative class is substantially fabricated and its Phase-2 result is",
               "uninterpretable. Report that; do not quietly drop the benchmark.", ""]
        (OUT / "FACTUALITY_AR.md").write_text("\n".join(md) + "\n")
        print(f"\n[written] {OUT / 'factuality_ar.json'}\n[written] {OUT / 'FACTUALITY_AR.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
