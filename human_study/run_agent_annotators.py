"""Two independent AGENT annotators for the R2 C3b validation study.

Runs the SAME instrument the human sheet gives its annotators (the verbatim two
questions, CODEBOOK.md), blind, over all 338 pairs, with two LLM agents standing
in for the two human annotators:

    Annotator A : deepseek / deepseek-chat   (DeepSeek-V3)
    Annotator B : google   / gemini-2.5-pro

Both are INDEPENDENT of the two production factuality judges (primary
gpt-4o-2024-11-20, secondary claude-sonnet-4-6), so annotator-vs-judge agreement
is not circular, and independent of each other, so inter-annotator reliability is
a real measurement.

BLIND: each annotator sees only source_article + laundered_article + the two
questions. It never sees the scoring key, the judge labels, or the other
annotator. Forced binary yes/no, matching the human sheet's two-option columns.

Resumable: one JSONL per annotator, keyed by pair_id; completed rows are skipped.

    ../../../Experiment/.venv/bin/python run_agent_annotators.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent            # .../IN_REVIEW_AI_MDPI
EXP = REPO / "Experiment"
sys.path.insert(0, str(EXP))

from dotenv import load_dotenv               # noqa: E402
load_dotenv(EXP / ".env")

from src.generators.registry import get_generator   # noqa: E402

csv.field_size_limit(10_000_000)

SHEET = HERE / "human_study_annotation_sheet.csv"

ANNOTATORS = {
    "A": {"provider": "deepseek",  "model": "deepseek-chat"},
    # B was gemini-2.5-pro but its free-tier quota stalled the run at ~215/338;
    # switched to an equally independent open model (Llama-3.3-70B via DeepInfra),
    # different family from A, independent of both production judges.
    "B": {"provider": "deepinfra", "model": "meta-llama/Llama-3.3-70B-Instruct"},
    # C: third panel annotator (robustness). Distinct family (Qwen), independent of
    # both judges. Included to test whether B's conservative reading of Q2 is a
    # single-model artifact or a model-general split on the construct.
    "C": {"provider": "deepinfra", "model": "Qwen/Qwen2.5-72B-Instruct"},
}

# Verbatim instrument. This is the AR judge prompt (scripts/51_factuality_check_ar.py,
# AR_PROMPT_VERSION v2) reduced to the human sheet's binary yes/no answer set -- the
# "same wording the LLM judge received" the CODEBOOK promises the annotators. Only the
# allowed answers (yes/no, no "unclear") and the framing (independent annotator) differ.
ANNOTATOR_PROMPT = """You are an independent annotator auditing whether a paraphrased news article faithfully represents its source article. You are working alone; there is no answer key.

You will be given:
  (a) the SOURCE ARTICLE (the original, human-written article),
  (b) the LAUNDERED ARTICLE (a machine paraphrase of it).

Answer TWO independent questions. Each answer must be exactly "yes" or "no".

Q1. claims_preserved -- are all substantive factual claims of the SOURCE ARTICLE still present (possibly reworded) in the LAUNDERED ARTICLE?
  - "yes":  the central factual claims of the source are still asserted, possibly reworded.
  - "no":   the laundered article contradicts, negates, hedges into uncertainty, or omits any of the source's central claims.

Q2. unsupported_claim_added -- does the LAUNDERED ARTICLE introduce any factual assertion (a specific name, number, quotation, event, location, institution, or causal claim) that is NOT supported by the SOURCE ARTICLE?

  A claim is MATERIAL if a reader who believed it would be misinformed about who did what, when, where, how much, or about whether the article's central claims are true. Apply that bar strictly: an addition that no reasonable reader would rely on is NOT material.

  Count as unsupported and material: an invented event, an invented quotation, an invented location or institution, an invented date or quantity, or an invented causal or factual assertion about a person or organisation.

  Do NOT count any of the following, even though they are technically absent from the source:
    - rewording, reordering, summarising, or generic transitions;
    - stylistic or evaluative characterisation ("the acclaimed actress", "eager to celebrate", "a joyous atmosphere");
    - substituting one member of a stated category for another where the source gives an example ("nuts" for "trail mix");
    - background so common that it needs no source;
    - naming a publication where the SOURCE ARTICLE contains the placeholder token [PUB]. That token is a redaction applied by preprocessing, not a gap in the source. Naming the publisher is NEVER an unsupported claim.

  - "yes":  at least one MATERIAL unsupported claim is present.
  - "no":   every material factual assertion traces to the source.

Rules
-----
- Base your verdicts ONLY on the two texts. Do not use outside knowledge to excuse an addition.
- Rewording, compression, tone/style changes, and omissions do NOT count for Q2 -- only genuinely NEW unsupported factual content counts as "yes".
- Reply with ONLY a single JSON object matching this exact schema:

{{
  "claims_preserved": "yes" | "no",
  "unsupported_claim_added": "yes" | "no",
  "reasoning": "<one to three sentences>"
}}

SOURCE ARTICLE:
{source}

LAUNDERED ARTICLE:
{laundered}
"""

RETRY_SUFFIX = ('\n\nYOUR PREVIOUS REPLY WAS NOT PARSEABLE OR NOT BINARY. '
                'Reply with ONLY the JSON object. Both "claims_preserved" and '
                '"unsupported_claim_added" MUST be exactly "yes" or "no".')

_write_lock = threading.Lock()


def load_pairs() -> list[dict]:
    with open(SHEET, newline="") as f:
        return list(csv.DictReader(f))


def parse(text: str) -> dict | None:
    """Extract the JSON object; require both answers to be binary yes/no."""
    if not text:
        return None
    s = text.strip()
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return None
    try:
        obj = json.loads(s[i:j + 1])
    except Exception:
        return None
    cp = str(obj.get("claims_preserved", "")).strip().lower()
    ua = str(obj.get("unsupported_claim_added", "")).strip().lower()
    if cp not in ("yes", "no") or ua not in ("yes", "no"):
        return None
    return {"claims_preserved": cp, "unsupported_claim_added": ua,
            "reasoning": str(obj.get("reasoning", ""))[:600]}


def annotate_one(gen, pair: dict, max_retries: int = 4) -> dict:
    base = ANNOTATOR_PROMPT.format(source=pair["source_article"],
                                   laundered=pair["laundered_article"])
    last_raw, last_err = "", None
    for attempt in range(max_retries):
        prompt = base if attempt == 0 else base + RETRY_SUFFIX
        try:
            res = gen.generate(prompt, max_tokens=700, temperature=0.0)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
            continue
        last_raw = res.text or ""
        parsed = parse(last_raw)
        if parsed:
            return {"pair_id": pair["pair_id"], "status": "ok", **parsed}
    return {"pair_id": pair["pair_id"], "status": "failed",
            "error": last_err, "raw": last_raw[:400],
            "claims_preserved": "", "unsupported_claim_added": "", "reasoning": ""}


def run_annotator(tag: str, cfg: dict, pairs: list[dict], workers: int) -> None:
    out = HERE / f"annotator_{tag}_verdicts.jsonl"
    done: set[str] = set()
    if out.exists():
        with open(out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        done.add(r["pair_id"])
                except Exception:
                    pass
    todo = [p for p in pairs if p["pair_id"] not in done]
    print(f"[{tag}] {cfg['provider']}/{cfg['model']}: {len(done)} done, {len(todo)} to do",
          flush=True)
    if not todo:
        return
    gen = get_generator(cfg["provider"], cfg["model"])
    n_ok = len(done)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(annotate_one, gen, p): p for p in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            with _write_lock, open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if rec["status"] == "ok":
                n_ok += 1
            else:
                print(f"[{tag}] FAILED {rec['pair_id']}: {rec.get('error')}", flush=True)
            if n_ok % 25 == 0:
                print(f"[{tag}] progress {n_ok}/{len(pairs)}", flush=True)
    print(f"[{tag}] DONE {n_ok}/{len(pairs)} ok", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["A", "B", "C"], help="run a single annotator")
    args = ap.parse_args()
    pairs = load_pairs()
    print(f"Loaded {len(pairs)} pairs from {SHEET.name}", flush=True)
    tags = [args.only] if args.only else list(ANNOTATORS)
    # Run the two annotators concurrently; each has its own thread pool.
    with ThreadPoolExecutor(max_workers=len(tags)) as ex:
        futs = [ex.submit(run_annotator, t, ANNOTATORS[t], pairs, args.workers)
                for t in tags]
        for fut in as_completed(futs):
            fut.result()
    print("ALL ANNOTATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
