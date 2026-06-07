"""V0 generation for v5: three commercial-LLM-family AI-fake (AF) populations per benchmark.

For each (benchmark, v0_source) cell, reads the HF subset of
data/sources/{benchmark}/articles.jsonl (label == 1), and generates one
AF article per HF source via the corresponding v0_generator (anchor =
Claude Sonnet 4.6, gpt = GPT-4o-2024-11-20, gemini = Gemini-2.5-Pro).

Per-benchmark length target is the HF median word count plus-or-minus 20
percent; the prompt is the unified v5_default template defined in
configs/chains.yaml.

Guardrails per call (configs/guardrails.yaml):
  - refusal regex sweep over output
  - length sanity in [target * 0.6, target * 1.6]
  - V0 grounding: named-entity Jaccard with HF source (>= 0.20). Optional
    sentence-embedding cosine (>= 0.40) if sentence-transformers is
    installed; otherwise NE-Jaccard only. Fallback NE proxy when spaCy is
    not installed is a regex over capitalised multi-word spans.

Checkpoints
-----------
  results/v0/{benchmark}/{v0_source}/checkpoint.jsonl  -- every call (accepted or flagged)
  results/v0/{benchmark}/{v0_source}/progress.json     -- periodic
  results/refusals/v0_{benchmark}_{v0_source}.jsonl
  results/length_anomalies/v0_{benchmark}_{v0_source}.jsonl
  results/v0_grounding_flags/v0_{benchmark}_{v0_source}.jsonl

Accepted records also land in:
  data/v0/{v0_source}/{benchmark}/af.jsonl

Usage
-----
    python scripts/30_generate_v0.py                          # full matrix, resume
    python scripts/30_generate_v0.py --benchmarks fakenewsnet
    python scripts/30_generate_v0.py --v0_sources anchor gpt
    python scripts/30_generate_v0.py --limit 10               # smoke test
    python scripts/30_generate_v0.py --rerun                  # ignore checkpoints
    python scripts/30_generate_v0.py --no-grounding
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as fh:
        return yaml.safe_load(fh)


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _deterministic_id(benchmark: str, parent_id: str, v0_source: str) -> str:
    key = f"v0|{benchmark}|{parent_id}|{v0_source}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _compile_refusal_patterns(guardrails: dict) -> list[re.Pattern[str]]:
    patterns = guardrails.get("refusal_detection", {}).get("patterns", [])
    return [re.compile(p) for p in patterns]


def _refusal_check(text: str, patterns: list[re.Pattern[str]], min_chars: int) -> tuple[bool, str | None]:
    if len(text) < min_chars:
        return True, f"under_min_chars({len(text)}<{min_chars})"
    for pat in patterns:
        if pat.search(text):
            return True, pat.pattern
    return False, None


def _split_title_body(text: str) -> tuple[str, str]:
    text = (text or "").strip()
    if not text:
        return "", ""
    lines = text.splitlines()
    title = ""
    body_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped:
            title = stripped
            body_start = i + 1
            break
    title = title.lstrip("#").strip().strip('"').strip("'").strip("*").strip()
    while body_start < len(lines) and not lines[body_start].strip():
        body_start += 1
    body = "\n".join(lines[body_start:]).strip()
    if not body:
        body = text
    return title, body


def _ne_set(text: str) -> set[str]:
    """Cheap regex NE proxy: capitalised multi-word spans, URLs stripped, length>=3."""
    text = URL_RE.sub(" ", text or "")
    spans = set()
    for m in CAPWORD_RE.findall(text):
        token = m.strip().lower()
        if len(token) >= 3:
            spans.add(token)
    return spans


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _grounding_check(hf_text: str, v0_text: str, min_jaccard: float) -> tuple[bool, float]:
    """Return (flagged, score). flagged=True means score < min_jaccard."""
    score = _jaccard(_ne_set(hf_text), _ne_set(v0_text))
    return score < min_jaccard, score


def _length_flag(actual_wc: int, target_wc: int, min_ratio: float, max_ratio: float) -> str:
    lo = int(target_wc * min_ratio)
    hi = int(target_wc * max_ratio)
    if actual_wc < lo:
        return "too_short"
    if actual_wc > hi:
        return "too_long"
    return "ok"


def _hf_records(articles_path: Path) -> list[dict]:
    return [r for r in _load_jsonl(articles_path) if r.get("label") == 1]


def _hf_median_word_count(hf: list[dict]) -> int:
    wcs = [int(r.get("word_count") or len((r.get("text") or "").split())) for r in hf]
    return int(statistics.median(wcs)) if wcs else 0


def _build_prompt(template: str, claim: str, min_wc: int, max_wc: int) -> str:
    return (
        template.replace("{CLAIM}", claim.strip())
        .replace("{MIN_WC}", str(min_wc))
        .replace("{MAX_WC}", str(max_wc))
    )


def _process_cell(
    benchmark: str,
    v0_key: str,
    v0_provider: str,
    v0_model: str,
    prompt_template: str,
    hf: list[dict],
    target_wc: int,
    min_wc: int,
    max_wc: int,
    guardrails: dict,
    out_dirs: dict[str, Path],
    workers: int,
    limit: int | None,
    do_grounding: bool,
    rerun: bool,
    rerun_errors: bool = False,
) -> dict[str, int]:
    checkpoint_path = out_dirs["checkpoint"]
    progress_path = out_dirs["progress"]
    af_path = out_dirs["af"]
    refusal_log = out_dirs["refusals"]
    length_log = out_dirs["length"]
    grounding_log = out_dirs["grounding"]

    if rerun:
        for p in (checkpoint_path, progress_path, af_path, refusal_log, length_log, grounding_log):
            if p.exists():
                p.unlink()

    # Surgical retry of error-status records only: rewrite checkpoint
    # without error rows so resume mode will re-attempt those parent_ids.
    if rerun_errors and checkpoint_path.exists():
        kept = []
        retried = 0
        with checkpoint_path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    kept.append(line)
                    continue
                if rec.get("status") == "error":
                    retried += 1
                    continue
                kept.append(line)
        backup = checkpoint_path.with_suffix(".jsonl.bak")
        checkpoint_path.rename(backup)
        with checkpoint_path.open("w") as fh:
            for line in kept:
                fh.write(line + "\n")
        print(f"  [{benchmark}/{v0_key}] --rerun-errors: cleared {retried} error rows "
              f"(backup at {backup.name}); will retry those parent_ids")

    completed = load_completed_ids(checkpoint_path, id_field="parent_id")
    todo = [r for r in hf if r["id"] not in completed]
    if limit is not None:
        todo = todo[:limit]

    if not todo:
        print(f"  [{benchmark}/{v0_key}] nothing to do (already {len(completed)} done)")
        return {"already_done": len(completed), "attempted": 0, "accepted": 0, "refused": 0,
                "length_flagged": 0, "grounding_flagged": 0, "errored": 0}

    generator = get_generator(v0_provider, model=v0_model)
    refusal_patterns = _compile_refusal_patterns(guardrails)
    min_chars = int(guardrails.get("refusal_detection", {}).get("min_output_length_chars", 200))
    len_cfg = guardrails.get("length_sanity", {})
    min_ratio = float(len_cfg.get("min_ratio_vs_target", 0.6))
    max_ratio = float(len_cfg.get("max_ratio_vs_target", 1.6))
    g_cfg = guardrails.get("grounding", {}).get("v0_grounding", {})
    min_jaccard = float(g_cfg.get("min_jaccard", 0.20))

    tracker = ProgressTracker(
        task_id=f"v0/{benchmark}/{v0_key}",
        progress_path=progress_path,
        total_target=len(todo) + len(completed),
        completed=len(completed),
    )

    counts = {"accepted": 0, "refused": 0, "length_flagged": 0, "grounding_flagged": 0, "errored": 0}
    write_lock = threading.Lock()
    start = time.time()

    def handle(idx: int, hf_record: dict) -> None:
        parent_id = hf_record["id"]
        record_id = _deterministic_id(benchmark, parent_id, v0_key)
        claim = (hf_record.get("title") or "").strip()
        if not claim:
            body0 = (hf_record.get("text") or "").strip()
            claim = body0.split(".")[0][:200]
        prompt = _build_prompt(prompt_template, claim, min_wc, max_wc)

        ts = _now()
        try:
            # Gemini-2.5-Pro uses 128 thinking tokens (bounded in google_llm.py);
            # other providers don't have thinking overhead. Bumping to 3500
            # gives ~3300 tokens of pure output for Gemini Pro and is harmless
            # (still upper-bounded) for Anthropic/OpenAI.
            result = generator.generate(prompt, max_tokens=3500, temperature=0.7)
        except Exception as exc:
            err_rec = {
                "id": record_id, "parent_id": parent_id, "benchmark": benchmark,
                "v0_source": v0_key, "model": v0_model, "status": "error",
                "error_type": type(exc).__name__, "error_msg": str(exc)[:300], "ts": ts,
            }
            with write_lock:
                append_checkpoint(checkpoint_path, err_rec)
                counts["errored"] += 1
                tracker.add_failed(1)
            print(f"  [{benchmark}/{v0_key}] {idx+1}/{len(todo)} ERROR {parent_id}: {type(exc).__name__}")
            return

        title, body = _split_title_body(result.text)
        actual_wc = len(body.split())

        refused, refusal_marker = _refusal_check(body, refusal_patterns, min_chars)

        length_status = _length_flag(actual_wc, target_wc, min_ratio, max_ratio)

        grounding_flag = False
        grounding_score: float | None = None
        if do_grounding and not refused:
            grounding_flag, grounding_score = _grounding_check(
                hf_record.get("text") or "", body, min_jaccard
            )

        if refused:
            status = "refused"
        elif length_status != "ok":
            status = f"length_{length_status}"
        elif grounding_flag:
            status = "grounding_flag"
        else:
            status = "accepted"

        record = {
            "id": record_id,
            "parent_id": parent_id,
            "benchmark": benchmark,
            "claim_id": parent_id,
            "class": "af",
            "v0_source": v0_key,
            "provider": v0_provider,
            "model": v0_model,
            "title": title,
            "body": body,
            "target_word_count": target_wc,
            "actual_word_count": actual_wc,
            "status": status,
            "meta": {
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "stop_reason": (result.metadata or {}).get("stop_reason")
                    or (result.metadata or {}).get("finish_reason"),
                "refusal_flag": refused,
                "refusal_marker": refusal_marker,
                "length_flag": length_status,
                "grounding_method": "ne_jaccard_regex" if do_grounding else "skipped",
                "grounding_score": grounding_score,
                "grounding_flag": grounding_flag,
                "prompt_template_id": "v0_prompt.v5_default",
                "claim_used": claim,
            },
            "ts": ts,
        }

        with write_lock:
            append_checkpoint(checkpoint_path, record)
            if status == "accepted":
                with af_path.open("a") as af_fh:
                    af_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["accepted"] += 1
                tracker.add_completed(1)
            elif status == "refused":
                with refusal_log.open("a") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["refused"] += 1
                tracker.add_refused(1)
            elif status.startswith("length_"):
                with length_log.open("a") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["length_flagged"] += 1
                tracker.add_flagged(1)
            elif status == "grounding_flag":
                with grounding_log.open("a") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["grounding_flagged"] += 1
                tracker.add_flagged(1)

        elapsed = time.time() - start
        rate = (counts["accepted"] + counts["refused"] + counts["length_flagged"]
                + counts["grounding_flagged"] + counts["errored"]) / max(elapsed, 1e-3)
        eta_min = (len(todo) - (idx + 1)) / max(rate, 1e-3) / 60
        print(
            f"  [{benchmark}/{v0_key}] {idx+1}/{len(todo)} {status:<15} {parent_id} "
            f"wc={actual_wc} g={grounding_score if grounding_score is not None else '-'} "
            f"ETA={eta_min:.0f}m"
        )

    for p in (af_path, refusal_log, length_log, grounding_log):
        p.parent.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(handle, i, r) for i, r in enumerate(todo)]
        for fut in as_completed(futures):
            fut.result()

    tracker.flush()
    return {
        "already_done": len(completed),
        "attempted": len(todo),
        **counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="v5 V0 generation: 3 generators x 3 benchmarks.")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="Subset of benchmark keys (default: all in configs/datasets.yaml).")
    parser.add_argument("--v0_sources", nargs="+", default=None,
                        help="Subset of v0_generators keys (anchor, gpt, gemini).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Generate at most N AF per cell (smoke-test knob).")
    parser.add_argument("--rerun", action="store_true",
                        help="Discard existing checkpoints / outputs for selected cells and start fresh.")
    parser.add_argument("--rerun-errors", action="store_true",
                        help="Surgical retry: clear only status=error rows from checkpoint and retry those parent_ids. Keeps accepted/refused/flagged rows intact.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent API requests per cell (default 4).")
    parser.add_argument("--no-grounding", dest="grounding", action="store_false",
                        help="Skip V0 grounding check (NE-Jaccard vs HF source).")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")

    datasets_cfg = _load_yaml("datasets.yaml")
    models_cfg = _load_yaml("models.yaml")
    chains_cfg = _load_yaml("chains.yaml")
    guardrails_cfg = _load_yaml("guardrails.yaml")

    prompt_template = chains_cfg["v0_prompt"]["v5_default"]["text"]

    v0_generators = models_cfg["v0_generators"]
    if args.v0_sources:
        bad = [k for k in args.v0_sources if k not in v0_generators]
        if bad:
            print(f"Unknown v0_sources: {bad}. Available: {list(v0_generators)}", file=sys.stderr)
            return 2
        v0_keys = args.v0_sources
    else:
        v0_keys = list(v0_generators.keys())

    benchmark_keys = list(datasets_cfg["datasets"].keys())
    if args.benchmarks:
        bad = [b for b in args.benchmarks if b not in benchmark_keys]
        if bad:
            print(f"Unknown benchmarks: {bad}. Available: {benchmark_keys}", file=sys.stderr)
            return 2
        benchmark_keys = args.benchmarks

    print(f"V0 matrix: {len(benchmark_keys)} benchmarks x {len(v0_keys)} v0_sources")
    print(f"  benchmarks: {benchmark_keys}")
    print(f"  v0_sources: {v0_keys}")
    if args.limit is not None:
        print(f"  --limit {args.limit} (smoke test mode)")
    if not args.grounding:
        print("  --no-grounding (grounding check skipped)")

    grand_totals: dict[str, int] = {"already_done": 0, "attempted": 0, "accepted": 0,
                                    "refused": 0, "length_flagged": 0,
                                    "grounding_flagged": 0, "errored": 0}

    for benchmark in benchmark_keys:
        articles_path = REPO_ROOT / "data" / "sources" / benchmark / "articles.jsonl"
        if not articles_path.exists():
            print(f"\n[{benchmark}] SKIP: no articles.jsonl at {articles_path.relative_to(REPO_ROOT)}")
            continue
        hf = _hf_records(articles_path)
        if not hf:
            print(f"\n[{benchmark}] SKIP: 0 HF (label=1) records in {articles_path.name}")
            continue
        median_wc = _hf_median_word_count(hf)
        # V0 outputs must be article-shaped. If the benchmark's HF median is
        # below 250 (claim-level corpora like IFND), bump the V0 target to
        # 400 so the laundering pipeline gets article-length AF inputs.
        if median_wc < 250:
            target_wc = 400
            print(f"\n[{benchmark}] HF median_wc={median_wc} (<250, claim-level); "
                  f"V0 target overridden to {target_wc} words.")
        else:
            target_wc = median_wc
        min_wc = int(target_wc * 0.8)
        max_wc = int(target_wc * 1.2)
        print(f"[{benchmark}] HF n={len(hf)}, target_wc={target_wc}, "
              f"prompt window {min_wc}-{max_wc}")

        for v0_key in v0_keys:
            v0_cfg = v0_generators[v0_key]
            v0_provider = v0_cfg["provider"]
            v0_model = v0_cfg["model"]
            print(f"\n  -> {v0_key} ({v0_provider}/{v0_model})")

            out_dirs = {
                "checkpoint": REPO_ROOT / "results" / "v0" / benchmark / v0_key / "checkpoint.jsonl",
                "progress":   REPO_ROOT / "results" / "v0" / benchmark / v0_key / "progress.json",
                "af":         REPO_ROOT / "data" / "v0" / v0_key / benchmark / "af.jsonl",
                "refusals":   REPO_ROOT / "results" / "refusals" / f"v0_{benchmark}_{v0_key}.jsonl",
                "length":     REPO_ROOT / "results" / "length_anomalies" / f"v0_{benchmark}_{v0_key}.jsonl",
                "grounding":  REPO_ROOT / "results" / "v0_grounding_flags" / f"v0_{benchmark}_{v0_key}.jsonl",
            }

            cell_counts = _process_cell(
                benchmark=benchmark,
                v0_key=v0_key,
                v0_provider=v0_provider,
                v0_model=v0_model,
                prompt_template=prompt_template,
                hf=hf,
                target_wc=target_wc,
                min_wc=min_wc,
                max_wc=max_wc,
                guardrails=guardrails_cfg,
                out_dirs=out_dirs,
                workers=args.workers,
                limit=args.limit,
                do_grounding=args.grounding,
                rerun=args.rerun,
                rerun_errors=args.rerun_errors,
            )
            for k, v in cell_counts.items():
                grand_totals[k] = grand_totals.get(k, 0) + int(v)
            print(f"    cell totals: {cell_counts}")

    print("\n==================== overall ====================")
    print(json.dumps(grand_totals, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
