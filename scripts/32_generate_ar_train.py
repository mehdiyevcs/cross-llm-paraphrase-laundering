"""Adversarial control: train-split AR generation (AI rewrite of train HR).

Mirror of 31_generate_ar.py, but for the TRAIN split instead of the test split.
31 only laundered the 200 test-split reals because the Phase 2 eval negative
class is exactly that pool. The adversarial-training control needs a DISJOINT
register-matched real class to TRAIN on, so this script rewrites the train-split
real articles into AI register (AR), writing them under the "ar_train" source key.

Pipeline position:
  31_generate_ar.py      -> data/v0/ar/{benchmark}/af.jsonl        (200 test reals)
  32_generate_ar_train.py-> data/v0/ar_train/{benchmark}/af.jsonl  (700 train reals)
Both are then laundered by 40_launder.py:
  python scripts/40_launder.py --v0_sources ar_train --prompts v1_minimal

Leakage guarantee: train.jsonl (label==0) and test.jsonl (label==0) are disjoint
by construction (verified: 0 id overlap), so an adversarial detector trained on
laundered ar_train never sees any test-AR article.

Input
-----
  data/sources/{benchmark}/splits/train.jsonl   -- the 700 label=0 (real) train records

Output (V0-compatible schema so 40_launder.py reads it unchanged)
-----------------------------------------------------------------
  data/v0/ar_train/{benchmark}/af.jsonl              -- accepted AR records
  results/v0/{benchmark}/ar_train/checkpoint.jsonl   -- every call
  results/v0/{benchmark}/ar_train/progress.json
  results/refusals/ar_train_{benchmark}.jsonl
  results/length_anomalies/ar_train_{benchmark}.jsonl
  results/v0_grounding_flags/ar_train_{benchmark}.jsonl

Generator: the anchor model (Claude Sonnet 4.6), identical to 31_generate_ar.py.

Usage
-----
    python scripts/32_generate_ar_train.py --workers 8
    python scripts/32_generate_ar_train.py --benchmarks welfake --limit 10   # smoke
    python scripts/32_generate_ar_train.py --rerun-errors                    # retry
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

SOURCE_KEY = "ar_train"  # distinguishes train-AR from the test-AR ("ar") source


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as fh:
        return yaml.safe_load(fh)


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _deterministic_id(benchmark: str, parent_id: str) -> str:
    key = f"{SOURCE_KEY}|{benchmark}|{parent_id}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _compile_refusal_patterns(guardrails: dict) -> list[re.Pattern[str]]:
    pats = guardrails.get("refusal_detection", {}).get("regex_patterns", [])
    return [re.compile(p, re.IGNORECASE) for p in pats]


def _refusal_check(text: str, patterns: list[re.Pattern[str]],
                   min_chars: int) -> tuple[bool, str | None]:
    if len(text.strip()) < min_chars:
        return True, "too_short"
    for pat in patterns:
        m = pat.search(text)
        if m:
            return True, m.group(0)[:80]
    return False, None


def _split_title_body(text: str) -> tuple[str, str]:
    text = (text or "").strip()
    if not text:
        return "", ""
    lines = text.split("\n", 1)
    title = lines[0].strip().lstrip("#").strip()
    body = lines[1].strip() if len(lines) > 1 else ""
    if not body:
        body = title
    return title, body


_CAPWORD = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")


def _ne_set(text: str) -> set[str]:
    return {w.lower() for w in _CAPWORD.findall(text or "")}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _grounding_check(hr_text: str, ar_text: str,
                     min_jaccard: float) -> tuple[bool, float]:
    score = _jaccard(_ne_set(hr_text), _ne_set(ar_text))
    return score < min_jaccard, score


def _length_flag(actual_wc: int, target_wc: int,
                 min_ratio: float, max_ratio: float) -> str:
    if target_wc <= 0:
        return "ok"
    ratio = actual_wc / target_wc
    if ratio < min_ratio:
        return "short"
    if ratio > max_ratio:
        return "long"
    return "ok"


def _build_prompt(template: str, article: str, min_wc: int, max_wc: int) -> str:
    return (template.replace("{ARTICLE}", article)
                    .replace("{MIN_WC}", str(min_wc))
                    .replace("{MAX_WC}", str(max_wc)))


def _v0_target_length(benchmark: str) -> int:
    """Median word count of the V0 anchor AF articles -- AR is generated to this
    same length window so article length cannot become a detector shortcut."""
    path = REPO_ROOT / "data" / "v0" / "anchor" / benchmark / "af.jsonl"
    wcs = sorted(int(r.get("actual_word_count") or 0)
                 for r in _load_jsonl(path) if r.get("status") == "accepted")
    return wcs[len(wcs) // 2] if wcs else 450


def _process_benchmark(
    benchmark: str,
    provider: str,
    model: str,
    prompt_template: str,
    hr_records: list[dict],
    target_wc: int,
    guardrails: dict,
    out_dirs: dict[str, Path],
    workers: int,
    do_grounding: bool,
    rerun: bool,
    rerun_errors: bool,
) -> dict[str, int]:
    checkpoint_path = out_dirs["checkpoint"]
    progress_path = out_dirs["progress"]
    ar_path = out_dirs["ar"]
    refusal_log = out_dirs["refusals"]
    length_log = out_dirs["length"]
    grounding_log = out_dirs["grounding"]

    if rerun:
        for p in (checkpoint_path, progress_path, ar_path, refusal_log,
                  length_log, grounding_log):
            if p.exists():
                p.unlink()

    if rerun_errors and checkpoint_path.exists():
        kept, retried = [], 0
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
        if retried:
            backup = checkpoint_path.with_suffix(".jsonl.bak")
            checkpoint_path.rename(backup)
            with checkpoint_path.open("w") as fh:
                for line in kept:
                    fh.write(line + "\n")
            print(f"  [{benchmark}/{SOURCE_KEY}] --rerun-errors: cleared {retried} error rows")

    completed = load_completed_ids(checkpoint_path, id_field="parent_id")
    todo = [r for r in hr_records if r["id"] not in completed]

    if not todo:
        print(f"  [{benchmark}/{SOURCE_KEY}] nothing to do (already {len(completed)} done)")
        return {"already_done": len(completed), "attempted": 0, "accepted": 0,
                "refused": 0, "length_flagged": 0, "grounding_flagged": 0, "errored": 0}

    generator = get_generator(provider, model=model)
    refusal_patterns = _compile_refusal_patterns(guardrails)
    min_chars = int(guardrails.get("refusal_detection", {}).get("min_output_length_chars", 200))
    len_cfg = guardrails.get("length_sanity", {})
    min_ratio = float(len_cfg.get("min_ratio_vs_target", 0.6))
    max_ratio = float(len_cfg.get("max_ratio_vs_target", 1.6))
    g_cfg = guardrails.get("grounding", {}).get("v0_grounding", {})
    min_jaccard = float(g_cfg.get("min_jaccard", 0.20))

    tracker = ProgressTracker(
        task_id=f"{SOURCE_KEY}/{benchmark}",
        progress_path=progress_path,
        total_target=len(todo) + len(completed),
        completed=len(completed),
    )
    counts = {"accepted": 0, "refused": 0, "length_flagged": 0,
              "grounding_flagged": 0, "errored": 0}
    write_lock = threading.Lock()
    start = time.time()

    for p in (ar_path, refusal_log, length_log, grounding_log):
        p.parent.mkdir(parents=True, exist_ok=True)

    def handle(idx: int, hr: dict) -> None:
        parent_id = hr["id"]
        record_id = _deterministic_id(benchmark, parent_id)
        title_in = (hr.get("title") or "").strip()
        body_in = (hr.get("text") or "").strip()
        article = (title_in + "\n\n" + body_in).strip()
        min_wc = int(target_wc * 0.8)
        max_wc = int(target_wc * 1.2)
        prompt = _build_prompt(prompt_template, article, min_wc, max_wc)
        ts = _now()

        try:
            result = generator.generate(prompt, max_tokens=3500, temperature=0.7)
        except Exception as exc:
            err = {"id": record_id, "parent_id": parent_id, "benchmark": benchmark,
                   "v0_source": SOURCE_KEY, "model": model, "status": "error",
                   "error_type": type(exc).__name__, "error_msg": str(exc)[:300], "ts": ts}
            with write_lock:
                append_checkpoint(checkpoint_path, err)
                counts["errored"] += 1
                tracker.add_failed(1)
            print(f"  [{benchmark}/{SOURCE_KEY}] {idx+1}/{len(todo)} ERROR {parent_id}: {type(exc).__name__}")
            return

        title, body = _split_title_body(result.text)
        actual_wc = len(body.split())
        refused, marker = _refusal_check(body, refusal_patterns, min_chars)
        length_status = _length_flag(actual_wc, target_wc, min_ratio, max_ratio)
        grounding_flag, grounding_score = (False, None)
        if do_grounding and not refused:
            grounding_flag, grounding_score = _grounding_check(body_in, body, min_jaccard)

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
            "class": "ar",
            "v0_source": SOURCE_KEY,
            "split": "train",
            "provider": provider,
            "model": model,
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
                "refusal_marker": marker,
                "length_flag": length_status,
                "grounding_method": "ne_jaccard_regex" if do_grounding else "skipped",
                "grounding_score": grounding_score,
                "grounding_flag": grounding_flag,
                "prompt_template_id": "ar_prompt.v5_default",
            },
            "ts": ts,
        }

        with write_lock:
            append_checkpoint(checkpoint_path, record)
            if status == "accepted":
                with ar_path.open("a") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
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
        done = sum(counts.values())
        rate = done / max(elapsed, 1e-3)
        eta_min = (len(todo) - (idx + 1)) / max(rate, 1e-3) / 60
        print(f"  [{benchmark}/{SOURCE_KEY}] {idx+1}/{len(todo)} {status:<15} {parent_id} "
              f"wc={actual_wc} g={grounding_score if grounding_score is not None else '-'} "
              f"ETA={eta_min:.0f}m")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(handle, i, r) for i, r in enumerate(todo)]
        for fut in as_completed(futures):
            fut.result()

    tracker.flush()
    return {"already_done": len(completed), "attempted": len(todo), **counts}


def _out_dirs(benchmark: str) -> dict[str, Path]:
    res = REPO_ROOT / "results"
    return {
        "checkpoint": res / "v0" / benchmark / SOURCE_KEY / "checkpoint.jsonl",
        "progress": res / "v0" / benchmark / SOURCE_KEY / "progress.json",
        "ar": REPO_ROOT / "data" / "v0" / SOURCE_KEY / benchmark / "af.jsonl",
        "refusals": res / "refusals" / f"{SOURCE_KEY}_{benchmark}.jsonl",
        "length": res / "length_anomalies" / f"{SOURCE_KEY}_{benchmark}.jsonl",
        "grounding": res / "v0_grounding_flags" / f"{SOURCE_KEY}_{benchmark}.jsonl",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Adversarial control: train-split AR generation (AI rewrite of train HR).")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="Subset of benchmark keys (default: all in datasets.yaml).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N real train articles per benchmark (smoke knob).")
    parser.add_argument("--workers", type=int, default=8,
                        help="Concurrent API requests (default 8).")
    parser.add_argument("--rerun", action="store_true",
                        help="Discard checkpoints/outputs and start fresh.")
    parser.add_argument("--rerun-errors", action="store_true",
                        help="Surgical retry of status=error rows only.")
    parser.add_argument("--no-grounding", dest="grounding", action="store_false",
                        help="Skip the NE-Jaccard grounding check.")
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

    anchor = models_cfg["v0_generators"]["anchor"]
    provider, model = anchor["provider"], anchor["model"]
    prompt_template = chains_cfg["ar_prompt"]["v5_default"]["text"]

    print("=" * 72)
    print("Adversarial control -- train-split AR generation (AI rewrite of train HR)")
    print("=" * 72)
    print(f"  benchmarks : {benchmark_keys}")
    print(f"  generator  : {provider}/{model}  (anchor)")
    print(f"  source key : {SOURCE_KEY}  ->  data/v0/{SOURCE_KEY}/<bench>/af.jsonl")
    print(f"  workers    : {args.workers}")
    print()

    grand: dict[str, int] = {}
    for benchmark in benchmark_keys:
        train_path = REPO_ROOT / "data" / "sources" / benchmark / "splits" / "train.jsonl"
        hr = [r for r in _load_jsonl(train_path) if int(r["label"]) == 0]
        if args.limit is not None:
            hr = hr[:args.limit]
        if not hr:
            print(f"[{benchmark}] SKIP: no real train articles at {train_path}")
            continue
        target_wc = _v0_target_length(benchmark)
        print(f"\n[{benchmark}] {len(hr)} train HR articles -> AR  (target ~{target_wc} words, "
              f"length-matched to V0/AF anchor)")
        counts = _process_benchmark(
            benchmark=benchmark, provider=provider, model=model,
            prompt_template=prompt_template, hr_records=hr, target_wc=target_wc,
            guardrails=guardrails_cfg, out_dirs=_out_dirs(benchmark),
            workers=args.workers, do_grounding=args.grounding,
            rerun=args.rerun, rerun_errors=args.rerun_errors,
        )
        print(f"  cell totals: {counts}")
        for k, v in counts.items():
            grand[k] = grand.get(k, 0) + int(v)

    print("\n" + "=" * 72)
    print(f"{SOURCE_KEY} generation overall:", json.dumps(grand, sort_keys=True))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
