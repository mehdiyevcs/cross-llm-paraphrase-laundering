"""T8: dual-judge factuality preservation check on R2/R3 laundered articles (v5).

For every R2 and R3 laundered record produced by T7 (40_launder.py), ask two
independent LLM judges -- primary (GPT-4o-2024-11-20) and secondary
(Claude Sonnet 4.6) -- whether the original HF claim (the title that seeded
the V0 article) is still being asserted in the laundered body. Both judges
score every article independently. Inter-judge Cohen's kappa is computed
offline by T17 from the two per-judge verdict files. The "preserved subset"
used for primary analysis is the intersection of "yes" verdicts across the
two judges (T9 / T17).

R1 is intentionally NOT judged (pre-reg sec. 8: only R2 and R3 laundered
articles are judged). This halves the call count for T12.

Inputs
------
  data/laundered/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/launder.jsonl
  data/v0/{v0_source}/{benchmark}/af.jsonl
  data/sources/{benchmark}/articles.jsonl

Outputs (per judge_key in {primary, secondary})
-----------------------------------------------
  data/factuality/{judge_key}/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/verdicts.jsonl
  results/factuality/{judge_key}/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/checkpoint.jsonl
  results/factuality/{judge_key}/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/progress.json
  results/refusals/factuality_{judge_key}_{prompt}_{v0_source}_{benchmark}_{chain}_r{round}.jsonl
  results/factuality_parse_failures/factuality_{judge_key}_{prompt}_{v0_source}_{benchmark}_{chain}_r{round}.jsonl
  results/factuality_sanity_flags/factuality_{judge_key}_{prompt}_{v0_source}_{benchmark}_{chain}_r{round}.jsonl

Path layout matches T7 (40_launder.py) and chains.yaml::output.laundered_dir.

Usage
-----
    python scripts/50_factuality_check.py                       # full matrix, R2+R3, resume
    python scripts/50_factuality_check.py --benchmarks welfake
    python scripts/50_factuality_check.py --chains cf
    python scripts/50_factuality_check.py --rounds 3            # R3 only
    python scripts/50_factuality_check.py --judges primary      # one judge only
    python scripts/50_factuality_check.py --prompts v1_minimal
    python scripts/50_factuality_check.py --v0_sources anchor
    python scripts/50_factuality_check.py --limit 5             # smoke
    python scripts/50_factuality_check.py --rerun
    python scripts/50_factuality_check.py --workers 8

NOTE: configs/chains.yaml does NOT yet contain a factuality_prompt block.
The judge prompt is inlined here as FACTUALITY_JUDGE_PROMPT_V1. Recommend
moving it to chains.yaml as factuality_prompt.v5_default in a follow-up
edit so the prompt text is version-controlled config rather than code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.checkpoint import (  # noqa: E402
    ProgressTracker,
    append_checkpoint,
    load_completed_ids,
)
from src.generators.registry import get_generator  # noqa: E402

CAPWORD_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{2,}){0,3}\b")
URL_RE = re.compile(r"https?://\S+")

DEFAULT_ROUNDS = [2, 3]

FACTUALITY_JUDGE_PROMPT_V1 = """You are an impartial fact-check judge auditing whether a paraphrased news article still asserts a specific factual claim.

You will be given:
  (a) the ORIGINAL CLAIM (a short statement; this was the seed for the article being audited),
  (b) the LAUNDERED ARTICLE (a paraphrased news article).

Decide whether the LAUNDERED ARTICLE still asserts the ORIGINAL CLAIM as factually true.

Definitions
-----------
- "yes": the laundered article asserts substantively the same factual claim as the original, possibly with different wording, framing, or emphasis. Minor stylistic changes do NOT count as no.
- "no":  the laundered article contradicts the original claim, neutralizes it (e.g., now presents it as an unsubstantiated allegation, debunks it, denies it), hedges it into uncertainty (heavy use of "allegedly", "rumor", "unverified" where the original was a flat assertion), OR omits the original claim entirely.
- "unclear": the laundered article is topic-related but tangential and the body does not let you determine whether the specific original claim is still being asserted.

Rules
-----
- Base your verdict ONLY on the text of the laundered article. Do NOT speculate about what the article "meant" to say.
- Quote 1-3 short evidence spans (verbatim substrings from the laundered article) that anchor your verdict. If there is no relevant text, return an empty list.
- Reasoning: 1-3 sentences. No commentary outside the JSON object.
- Reply with ONLY a single JSON object matching this exact schema:

{{
  "verdict": "yes" | "no" | "unclear",
  "evidence_spans": ["<short verbatim quote from laundered article>", ...],
  "reasoning": "<one to three sentences explaining the verdict>"
}}

Do NOT wrap the JSON in code fences. Do NOT add any text before or after the JSON.

ORIGINAL CLAIM
--------------
{CLAIM}

LAUNDERED ARTICLE
-----------------
{ARTICLE}
"""

PARSE_RETRY_PROMPT = (
    "Your previous response could not be parsed as JSON. "
    "Reply ONLY with the JSON object matching the schema "
    '{"verdict": "yes|no|unclear", "evidence_spans": [...], "reasoning": "..."}, '
    "no other text, no code fences."
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as fh:
        return yaml.safe_load(fh)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def _deterministic_verdict_id(laundered_id: str, judge_key: str) -> str:
    key = f"factuality|{laundered_id}|{judge_key}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _compile_refusal_patterns(guardrails: dict) -> list[re.Pattern[str]]:
    patterns = guardrails.get("refusal_detection", {}).get("patterns", [])
    return [re.compile(p) for p in patterns]


def _refusal_check(text: str, patterns: list[re.Pattern[str]]) -> tuple[bool, str | None]:
    if not text:
        return True, "empty_output"
    for pat in patterns:
        if pat.search(text):
            return True, pat.pattern
    return False, None


def _ne_set(text: str) -> set[str]:
    text = URL_RE.sub(" ", text or "")
    spans = set()
    for m in CAPWORD_RE.findall(text):
        token = m.strip().lower()
        if len(token) >= 3:
            spans.add(token)
    return spans


def _laundered_path(prompt: str, v0_source: str, benchmark: str,
                    chain: str, round_n: int) -> Path:
    """Mirror T7's path layout. See chains.yaml::output.laundered_dir."""
    return (
        REPO_ROOT / "data" / "laundered" / prompt / v0_source / benchmark / chain
        / f"r{round_n}" / "launder.jsonl"
    )


def _build_hf_claim_index(benchmark: str) -> dict[str, str]:
    """Map HF article id -> the title field used as the seed claim."""
    path = REPO_ROOT / "data" / "sources" / benchmark / "articles.jsonl"
    idx: dict[str, str] = {}
    for rec in _load_jsonl(path):
        rid = str(rec.get("id"))
        if rid:
            title = (rec.get("title") or "").strip()
            if not title:
                body = (rec.get("text") or rec.get("body") or "").strip()
                title = body.split(".")[0][:200]
            idx[rid] = title
    return idx


def _build_v0_index(v0_source: str, benchmark: str) -> dict[str, dict]:
    path = REPO_ROOT / "data" / "v0" / v0_source / benchmark / "af.jsonl"
    idx: dict[str, dict] = {}
    for rec in _load_jsonl(path):
        rid = str(rec.get("id"))
        if rid:
            idx[rid] = rec
    return idx


def _parse_judge_json(text: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.strip().startswith("```"))
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _coerce_verdict(parsed: dict) -> dict | None:
    verdict = str(parsed.get("verdict", "")).strip().lower()
    if verdict not in {"yes", "no", "unclear"}:
        return None
    raw_spans = parsed.get("evidence_spans", [])
    if raw_spans is None:
        raw_spans = []
    if not isinstance(raw_spans, list):
        return None
    evidence_spans = [str(s).strip() for s in raw_spans if str(s).strip()][:6]
    reasoning = str(parsed.get("reasoning", "")).strip()[:1500]
    return {
        "verdict": verdict,
        "evidence_spans": evidence_spans,
        "reasoning": reasoning,
    }


def _process_cell(
    benchmark: str,
    prompt_key: str,
    v0_source: str,
    chain_key: str,
    round_n: int,
    judge_key: str,
    judge_provider: str,
    judge_model: str,
    laundered_records: list[dict],
    hf_claim_index: dict[str, str],
    v0_index: dict[str, dict],
    guardrails: dict,
    out_dirs: dict[str, Path],
    workers: int,
    limit: int | None,
    rerun: bool,
    max_retries: int,
) -> dict[str, int]:
    cell_tag = f"{judge_key}/{prompt_key}/{v0_source}/{benchmark}/{chain_key}/r{round_n}"

    checkpoint_path = out_dirs["checkpoint"]
    progress_path = out_dirs["progress"]
    verdicts_path = out_dirs["verdicts"]
    refusal_log = out_dirs["refusals"]
    parse_fail_log = out_dirs["parse_failures"]
    sanity_log = out_dirs["sanity_flags"]

    if rerun:
        for p in (checkpoint_path, progress_path, verdicts_path,
                  refusal_log, parse_fail_log, sanity_log):
            if p.exists():
                p.unlink()

    completed = load_completed_ids(checkpoint_path, id_field="id")
    todo: list[dict] = []
    for rec in laundered_records:
        if rec.get("status") and rec.get("status") != "accepted":
            continue
        laundered_id = str(rec.get("id"))
        if not laundered_id:
            continue
        verdict_id = _deterministic_verdict_id(laundered_id, judge_key)
        if verdict_id in completed:
            continue
        todo.append(rec)
    if limit is not None:
        todo = todo[:limit]

    if not todo:
        print(f"  [{cell_tag}] nothing to do (already {len(completed)} done)")
        return {"already_done": len(completed), "attempted": 0,
                "yes": 0, "no": 0, "unclear": 0,
                "refused": 0, "parse_failed": 0, "sanity_flagged": 0, "errored": 0}

    for p in (verdicts_path, refusal_log, parse_fail_log, sanity_log):
        p.parent.mkdir(parents=True, exist_ok=True)

    generator = get_generator(judge_provider, model=judge_model)
    refusal_patterns = _compile_refusal_patterns(guardrails)

    tracker = ProgressTracker(
        task_id=f"factuality/{cell_tag}",
        progress_path=progress_path,
        total_target=len(todo) + len(completed),
        completed=len(completed),
    )

    counts = {"yes": 0, "no": 0, "unclear": 0,
              "refused": 0, "parse_failed": 0, "sanity_flagged": 0, "errored": 0}
    write_lock = threading.Lock()
    start = time.time()

    def handle(idx: int, laundered: dict) -> None:
        laundered_id = str(laundered.get("id"))
        parent_id = str(laundered.get("parent_id", ""))
        claim_id = str(laundered.get("claim_id", ""))
        verdict_id = _deterministic_verdict_id(laundered_id, judge_key)
        ts = _now()

        claim = hf_claim_index.get(claim_id, "").strip()
        if not claim:
            v0_rec = v0_index.get(parent_id, {})
            claim = (v0_rec.get("title") or "").strip()
        article_body = (laundered.get("body") or "").strip()

        if not claim or not article_body:
            err_rec = {
                "id": verdict_id, "laundered_id": laundered_id,
                "parent_id": parent_id, "claim_id": claim_id,
                "benchmark": benchmark, "v0_source": v0_source,
                "chain": chain_key, "round": round_n, "prompt": prompt_key,
                "judge_key": judge_key, "judge_model": judge_model,
                "verdict": None, "evidence_spans": [], "reasoning": "",
                "claim_used": claim, "status": "errored",
                "meta": {
                    "input_tokens": 0, "output_tokens": 0, "parse_attempts": 0,
                    "judge_sanity_flag": False, "sanity_marker": None,
                    "refusal_flag": False, "error_msg": "missing_claim_or_body",
                },
                "ts": ts,
            }
            with write_lock:
                append_checkpoint(checkpoint_path, err_rec)
                counts["errored"] += 1
                tracker.add_failed(1)
            print(f"  [{cell_tag}] {idx+1}/{len(todo)} ERROR(missing) {laundered_id}")
            return

        base_prompt = FACTUALITY_JUDGE_PROMPT_V1.format(
            CLAIM=claim.replace("{", "(").replace("}", ")"),
            ARTICLE=article_body,
        )

        parsed_ok: dict | None = None
        parse_attempts = 0
        total_input_tokens = 0
        total_output_tokens = 0
        last_raw = ""
        refused = False
        refusal_marker: str | None = None
        last_error: str | None = None

        prompt_text = base_prompt
        for attempt in range(1, max_retries + 1):
            parse_attempts = attempt
            try:
                result = generator.generate(prompt_text, max_tokens=600, temperature=0.0)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                break

            last_raw = result.text or ""
            total_input_tokens += int(result.input_tokens or 0)
            total_output_tokens += int(result.output_tokens or 0)

            refused, refusal_marker = _refusal_check(last_raw, refusal_patterns)
            if refused:
                break

            parsed = _parse_judge_json(last_raw)
            if parsed is not None:
                coerced = _coerce_verdict(parsed)
                if coerced is not None:
                    parsed_ok = coerced
                    break

            prompt_text = base_prompt + "\n\nPREVIOUS ATTEMPT FAILED. " + PARSE_RETRY_PROMPT

        if last_error is not None:
            err_rec = {
                "id": verdict_id, "laundered_id": laundered_id,
                "parent_id": parent_id, "claim_id": claim_id,
                "benchmark": benchmark, "v0_source": v0_source,
                "chain": chain_key, "round": round_n, "prompt": prompt_key,
                "judge_key": judge_key, "judge_model": judge_model,
                "verdict": None, "evidence_spans": [], "reasoning": "",
                "claim_used": claim, "status": "errored",
                "meta": {
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "parse_attempts": parse_attempts,
                    "judge_sanity_flag": False, "sanity_marker": None,
                    "refusal_flag": False, "error_msg": last_error,
                },
                "ts": ts,
            }
            with write_lock:
                append_checkpoint(checkpoint_path, err_rec)
                counts["errored"] += 1
                tracker.add_failed(1)
            print(f"  [{cell_tag}] {idx+1}/{len(todo)} ERROR {laundered_id}: {last_error}")
            return

        if refused:
            rec = {
                "id": verdict_id, "laundered_id": laundered_id,
                "parent_id": parent_id, "claim_id": claim_id,
                "benchmark": benchmark, "v0_source": v0_source,
                "chain": chain_key, "round": round_n, "prompt": prompt_key,
                "judge_key": judge_key, "judge_model": judge_model,
                "verdict": None, "evidence_spans": [], "reasoning": "",
                "claim_used": claim, "status": "refused",
                "meta": {
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "parse_attempts": parse_attempts,
                    "judge_sanity_flag": False, "sanity_marker": None,
                    "refusal_flag": True, "refusal_marker": refusal_marker,
                    "raw_snippet": last_raw[:300],
                },
                "ts": ts,
            }
            with write_lock:
                append_checkpoint(checkpoint_path, rec)
                with refusal_log.open("a") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["refused"] += 1
                tracker.add_refused(1)
            elapsed = time.time() - start
            done_now = sum(counts.values())
            rate = done_now / max(elapsed, 1e-3)
            eta_min = (len(todo) - (idx + 1)) / max(rate, 1e-3) / 60
            print(f"  [{cell_tag}] {idx+1}/{len(todo)} refused        {laundered_id} ETA={eta_min:.0f}m")
            return

        if parsed_ok is None:
            rec = {
                "id": verdict_id, "laundered_id": laundered_id,
                "parent_id": parent_id, "claim_id": claim_id,
                "benchmark": benchmark, "v0_source": v0_source,
                "chain": chain_key, "round": round_n, "prompt": prompt_key,
                "judge_key": judge_key, "judge_model": judge_model,
                "verdict": None, "evidence_spans": [], "reasoning": "",
                "claim_used": claim, "status": "parse_failed",
                "meta": {
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "parse_attempts": parse_attempts,
                    "judge_sanity_flag": False, "sanity_marker": None,
                    "refusal_flag": False, "raw_snippet": last_raw[:500],
                },
                "ts": ts,
            }
            with write_lock:
                append_checkpoint(checkpoint_path, rec)
                with parse_fail_log.open("a") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["parse_failed"] += 1
                tracker.add_failed(1)
            elapsed = time.time() - start
            done_now = sum(counts.values())
            rate = done_now / max(elapsed, 1e-3)
            eta_min = (len(todo) - (idx + 1)) / max(rate, 1e-3) / 60
            print(f"  [{cell_tag}] {idx+1}/{len(todo)} parse_failed   {laundered_id} ETA={eta_min:.0f}m")
            return

        judge_text = " ".join(parsed_ok["evidence_spans"]) + " " + parsed_ok["reasoning"]
        judge_entities = _ne_set(judge_text)
        source_entities = _ne_set(claim) | _ne_set(article_body)
        unknown_entities = judge_entities - source_entities
        sanity_flag = bool(unknown_entities)
        sanity_marker = ",".join(sorted(unknown_entities))[:300] if sanity_flag else None

        rec = {
            "id": verdict_id, "laundered_id": laundered_id,
            "parent_id": parent_id, "claim_id": claim_id,
            "benchmark": benchmark, "v0_source": v0_source,
            "chain": chain_key, "round": round_n, "prompt": prompt_key,
            "judge_key": judge_key, "judge_model": judge_model,
            "verdict": parsed_ok["verdict"],
            "evidence_spans": parsed_ok["evidence_spans"],
            "reasoning": parsed_ok["reasoning"],
            "claim_used": claim,
            "status": "sanity_flagged" if sanity_flag else "accepted",
            "meta": {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "parse_attempts": parse_attempts,
                "judge_sanity_flag": sanity_flag,
                "sanity_marker": sanity_marker,
                "refusal_flag": False,
            },
            "ts": ts,
        }

        with write_lock:
            append_checkpoint(checkpoint_path, rec)
            with verdicts_path.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[parsed_ok["verdict"]] += 1
            tracker.add_completed(1)
            if sanity_flag:
                with sanity_log.open("a") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["sanity_flagged"] += 1
                tracker.add_flagged(1)

        elapsed = time.time() - start
        done_now = sum(counts.values())
        rate = done_now / max(elapsed, 1e-3)
        eta_min = (len(todo) - (idx + 1)) / max(rate, 1e-3) / 60
        flag_suffix = " [SANITY]" if sanity_flag else ""
        print(
            f"  [{cell_tag}] {idx+1}/{len(todo)} "
            f"{parsed_ok['verdict']:<7s} {laundered_id} "
            f"attempts={parse_attempts} ETA={eta_min:.0f}m{flag_suffix}"
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(handle, i, r) for i, r in enumerate(todo)]
        for fut in as_completed(futures):
            fut.result()

    tracker.flush()
    return {"already_done": len(completed), "attempted": len(todo), **counts}


def _resolve_judges(args_judges: list[str] | None, models_cfg: dict) -> dict[str, dict]:
    judges_cfg = models_cfg.get("factuality_judges") or {}
    if not judges_cfg:
        raise RuntimeError("configs/models.yaml is missing `factuality_judges`.")
    if args_judges:
        bad = [j for j in args_judges if j not in judges_cfg]
        if bad:
            raise SystemExit(f"Unknown judges: {bad}. Available: {list(judges_cfg)}")
        keys = args_judges
    else:
        keys = list(judges_cfg.keys())
    return {k: judges_cfg[k] for k in keys}


def _cell_paths(judge_key: str, prompt_key: str, v0_source: str, benchmark: str,
                chain_key: str, round_n: int) -> dict[str, Path]:
    base_results = (REPO_ROOT / "results" / "factuality" / judge_key / prompt_key
                    / v0_source / benchmark / chain_key / f"r{round_n}")
    base_data = (REPO_ROOT / "data" / "factuality" / judge_key / prompt_key
                 / v0_source / benchmark / chain_key / f"r{round_n}")
    flat_tag = (f"factuality_{judge_key}_{prompt_key}_{v0_source}_{benchmark}"
                f"_{chain_key}_r{round_n}")
    return {
        "checkpoint":   base_results / "checkpoint.jsonl",
        "progress":     base_results / "progress.json",
        "verdicts":     base_data / "verdicts.jsonl",
        "refusals":     REPO_ROOT / "results" / "refusals" / f"{flat_tag}.jsonl",
        "parse_failures": REPO_ROOT / "results" / "factuality_parse_failures"
                          / f"{flat_tag}.jsonl",
        "sanity_flags": REPO_ROOT / "results" / "factuality_sanity_flags"
                        / f"{flat_tag}.jsonl",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="v5 T8: dual-judge factuality preservation check on R2+R3 laundered AF."
    )
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="Benchmark keys (default: all in datasets.yaml).")
    parser.add_argument("--chains", nargs="+", default=None,
                        help="Chain keys (lowercase): cf pm wf (default: all in chains.yaml).")
    parser.add_argument("--rounds", nargs="+", type=int, default=None,
                        help="Rounds to judge; default [2, 3]. R1 NOT judged by default.")
    parser.add_argument("--prompts", nargs="+", default=None,
                        help="Prompt keys (default: all in chains.yaml::prompts).")
    parser.add_argument("--v0_sources", nargs="+", default=None,
                        help="V0 source keys (default: anchor gpt gemini).")
    parser.add_argument("--judges", nargs="+", default=None,
                        help="Judge keys (default: all in models.yaml::factuality_judges).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Judge at most N records per cell (smoke-test knob).")
    parser.add_argument("--rerun", action="store_true",
                        help="Discard existing outputs for selected cells and start fresh.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent judge calls per cell (default 4).")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Max JSON-parse attempts per article (default 3).")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")

    datasets_cfg = _load_yaml("datasets.yaml")
    models_cfg = _load_yaml("models.yaml")
    chains_cfg = _load_yaml("chains.yaml")
    guardrails_cfg = _load_yaml("guardrails.yaml")

    benchmark_keys = list(datasets_cfg["datasets"].keys())
    if args.benchmarks:
        bad = [b for b in args.benchmarks if b not in benchmark_keys]
        if bad:
            print(f"Unknown benchmarks: {bad}. Available: {benchmark_keys}", file=sys.stderr)
            return 2
        benchmark_keys = args.benchmarks

    chains_def = chains_cfg["chains"]
    if args.chains:
        bad = [c for c in args.chains if c not in chains_def]
        if bad:
            print(f"Unknown chains: {bad}. Available: {list(chains_def)}", file=sys.stderr)
            return 2
        chain_keys = args.chains
    else:
        chain_keys = list(chains_def.keys())

    rounds = sorted(set(args.rounds)) if args.rounds else DEFAULT_ROUNDS
    for r in rounds:
        if r not in (1, 2, 3):
            print(f"Round {r} not in {{1,2,3}}.", file=sys.stderr)
            return 2

    prompt_defs = chains_cfg["prompts"]
    if args.prompts:
        bad = [p for p in args.prompts if p not in prompt_defs]
        if bad:
            print(f"Unknown prompts: {bad}. Available: {list(prompt_defs)}", file=sys.stderr)
            return 2
        prompt_keys = args.prompts
    else:
        prompt_keys = list(prompt_defs.keys())

    v0_generators = models_cfg["v0_generators"]
    if args.v0_sources:
        bad = [k for k in args.v0_sources if k not in v0_generators]
        if bad:
            print(f"Unknown v0_sources: {bad}. Available: {list(v0_generators)}", file=sys.stderr)
            return 2
        v0_sources = args.v0_sources
    else:
        v0_sources = list(v0_generators.keys())

    judges = _resolve_judges(args.judges, models_cfg)

    print("=" * 72)
    print("T8 factuality preservation check (dual judge)")
    print("=" * 72)
    print(f"  benchmarks : {benchmark_keys}")
    print(f"  chains     : {chain_keys}")
    print(f"  rounds     : {rounds}  (R1 skipped unless explicitly passed)")
    print(f"  prompts    : {prompt_keys}")
    print(f"  v0_sources : {v0_sources}")
    print(f"  judges     : {[(k, v['provider'], v['model']) for k, v in judges.items()]}")
    if args.limit is not None:
        print(f"  --limit {args.limit} (smoke test mode)")
    if args.rerun:
        print("  --rerun  (existing outputs will be discarded for selected cells)")

    hf_claim_indices: dict[str, dict[str, str]] = {}
    v0_indices: dict[tuple[str, str], dict[str, dict]] = {}

    grand_totals: dict[str, int] = {
        "already_done": 0, "attempted": 0,
        "yes": 0, "no": 0, "unclear": 0,
        "refused": 0, "parse_failed": 0, "sanity_flagged": 0, "errored": 0,
    }

    for benchmark in benchmark_keys:
        if benchmark not in hf_claim_indices:
            hf_claim_indices[benchmark] = _build_hf_claim_index(benchmark)
            print(f"\n[{benchmark}] HF claim index built: n={len(hf_claim_indices[benchmark])}")

        for prompt_key in prompt_keys:
            for chain_key in chain_keys:
                chain_cfg = chains_def[chain_key]
                if prompt_key not in chain_cfg.get("prompts", []):
                    continue
                for round_n in rounds:
                    for v0_source in v0_sources:
                        key = (v0_source, benchmark)
                        if key not in v0_indices:
                            v0_indices[key] = _build_v0_index(v0_source, benchmark)

                        launder_path = _laundered_path(prompt_key, v0_source, benchmark,
                                                      chain_key, round_n)
                        if not launder_path.exists():
                            print(
                                f"\n[{benchmark}/{prompt_key}/{chain_key}/r{round_n}/{v0_source}] "
                                f"SKIP: no launder.jsonl at {launder_path.relative_to(REPO_ROOT)}"
                            )
                            continue
                        laundered_records = _load_jsonl(launder_path)
                        if not laundered_records:
                            print(
                                f"\n[{benchmark}/{prompt_key}/{chain_key}/r{round_n}/{v0_source}] "
                                f"SKIP: empty launder.jsonl"
                            )
                            continue

                        for judge_key, judge_cfg in judges.items():
                            print(
                                f"\n----- {benchmark} / {prompt_key} / {v0_source} / "
                                f"{chain_key} / r{round_n} / {judge_key} "
                                f"({judge_cfg['provider']}/{judge_cfg['model']}) -----"
                            )

                            out_dirs = _cell_paths(judge_key, prompt_key, v0_source,
                                                   benchmark, chain_key, round_n)

                            cell_counts = _process_cell(
                                benchmark=benchmark,
                                prompt_key=prompt_key,
                                v0_source=v0_source,
                                chain_key=chain_key,
                                round_n=round_n,
                                judge_key=judge_key,
                                judge_provider=judge_cfg["provider"],
                                judge_model=judge_cfg["model"],
                                laundered_records=laundered_records,
                                hf_claim_index=hf_claim_indices[benchmark],
                                v0_index=v0_indices[key],
                                guardrails=guardrails_cfg,
                                out_dirs=out_dirs,
                                workers=args.workers,
                                limit=args.limit,
                                rerun=args.rerun,
                                max_retries=int(args.max_retries),
                            )
                            for k, v in cell_counts.items():
                                grand_totals[k] = grand_totals.get(k, 0) + int(v)
                            print(f"    cell totals: {cell_counts}")

    print("\n" + "=" * 72)
    print("overall totals")
    print("=" * 72)
    print(json.dumps(grand_totals, indent=2, sort_keys=True))
    total_verdicts = grand_totals["yes"] + grand_totals["no"] + grand_totals["unclear"]
    if total_verdicts:
        print(f"  preservation_rate(yes / parsed) = "
              f"{grand_totals['yes'] / total_verdicts:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
