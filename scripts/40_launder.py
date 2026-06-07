"""Paraphrase laundering for v5: CF/PM/WF chains x R1-R3 x v1/v2 prompts.

For each (benchmark, v0_source, prompt, chain, round) cell, read the
upstream input (V0 AF for R1, previous round's laundered output for R2/R3)
and produce a laundered article via the chain's round-specific paraphraser.

Chains and rounds are defined in configs/chains.yaml:
  CF: gpt-4o -> gemini-2.5-flash -> gpt-4o
  PM: gemini-2.5-flash -> gpt-4o -> gemini-2.5-flash
  WF: claude-haiku-4-5 -> claude-sonnet-4-6 -> claude-haiku-4-5

Two prompts per article slot are pre-registered:
  v1_minimal       (primary, all three chains)
  v2_preservation  (ablation, CF chain only; for H5)

The v2 ablation runs only on chains listed with v2_preservation in
chains.yaml. Currently that is CF only.

Guardrails (configs/guardrails.yaml):
  - refusal regex sweep over output
  - length sanity vs the immediate input body word count
  - laundering grounding: NE-Jaccard with immediate parent body (>= 0.20)

Checkpoints
-----------
  results/launder/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/checkpoint.jsonl
  results/launder/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/progress.json
  results/refusals/launder_{prompt}_{v0_source}_{benchmark}_{chain}_r{round}.jsonl
  results/length_anomalies/launder_{prompt}_{v0_source}_{benchmark}_{chain}_r{round}.jsonl
  results/laundering_grounding_flags/launder_{prompt}_{v0_source}_{benchmark}_{chain}_r{round}.jsonl

Accepted records land in:
  data/laundered/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/launder.jsonl

Usage
-----
    python scripts/40_launder.py                                # full matrix, resume
    python scripts/40_launder.py --benchmarks welfake
    python scripts/40_launder.py --chains cf
    python scripts/40_launder.py --rounds 1 2
    python scripts/40_launder.py --prompts v1_minimal
    python scripts/40_launder.py --v0_sources anchor gpt
    python scripts/40_launder.py --limit 5                      # smoke test
    python scripts/40_launder.py --rerun                        # ignore checkpoints
    python scripts/40_launder.py --workers 8
    python scripts/40_launder.py --no-grounding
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

ROUNDS = (1, 2, 3)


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


def _deterministic_id(prompt_key: str, v0_source: str, benchmark: str,
                      chain: str, round_n: int, parent_id: str) -> str:
    key = f"launder|{prompt_key}|{v0_source}|{benchmark}|{chain}|r{round_n}|{parent_id}"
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


def _grounding_check(parent_text: str, laundered_text: str,
                     min_jaccard: float) -> tuple[bool, float]:
    score = _jaccard(_ne_set(parent_text), _ne_set(laundered_text))
    return score < min_jaccard, score


def _length_flag(actual_wc: int, target_wc: int,
                 min_ratio: float, max_ratio: float) -> str:
    lo = int(target_wc * min_ratio)
    hi = int(target_wc * max_ratio)
    if actual_wc < lo:
        return "too_short"
    if actual_wc > hi:
        return "too_long"
    return "ok"


def _accepted_records(path: Path) -> list[dict]:
    """Read a launder.jsonl or V0 af.jsonl; return only status=accepted records."""
    if not path.exists():
        return []
    out = []
    for rec in _load_jsonl(path):
        if rec.get("status") == "accepted":
            out.append(rec)
    return out


def _build_paraphrase_prompt(template: str, article_title: str, article_body: str) -> str:
    template = template.strip()
    article_block = (
        f"ARTICLE:\nHeadline: {article_title.strip()}\n\n{article_body.strip()}\n"
        f"\nReturn the rewritten article. Keep a headline on the first line."
    )
    return f"{template}\n\n{article_block}"


def _process_cell(
    benchmark: str,
    v0_source: str,
    prompt_key: str,
    chain_key: str,
    round_n: int,
    provider: str,
    model: str,
    prompt_template: str,
    input_records: list[dict],
    guardrails: dict,
    sampling: dict,
    out_dirs: dict[str, Path],
    workers: int,
    limit: int | None,
    do_grounding: bool,
    rerun: bool,
    rerun_errors: bool = False,
) -> dict[str, int]:
    checkpoint_path = out_dirs["checkpoint"]
    progress_path = out_dirs["progress"]
    launder_path = out_dirs["launder"]
    refusal_log = out_dirs["refusals"]
    length_log = out_dirs["length"]
    grounding_log = out_dirs["grounding"]

    if rerun:
        for p in (checkpoint_path, progress_path, launder_path,
                  refusal_log, length_log, grounding_log):
            if p.exists():
                p.unlink()

    if rerun_errors and checkpoint_path.exists():
        kept: list[str] = []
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
        if retried > 0:
            backup = checkpoint_path.with_suffix(".jsonl.bak")
            checkpoint_path.rename(backup)
            with checkpoint_path.open("w") as fh:
                for line in kept:
                    fh.write(line + "\n")
            print(f"  [{benchmark}/{v0_source}/{prompt_key}/{chain_key}/r{round_n}] "
                  f"--rerun-errors: cleared {retried} error rows "
                  f"(backup {backup.name}); will retry those parent_ids")

    completed = load_completed_ids(checkpoint_path, id_field="parent_id")
    todo = [r for r in input_records if r["id"] not in completed]
    if limit is not None:
        todo = todo[:limit]

    cell_id = f"launder/{prompt_key}/{v0_source}/{benchmark}/{chain_key}/r{round_n}"

    if not todo:
        print(f"  [{cell_id}] nothing to do (already {len(completed)} done)")
        return {"already_done": len(completed), "attempted": 0, "accepted": 0,
                "refused": 0, "length_flagged": 0, "grounding_flagged": 0, "errored": 0}

    generator = get_generator(provider, model=model)
    refusal_patterns = _compile_refusal_patterns(guardrails)
    min_chars = int(guardrails.get("refusal_detection", {}).get("min_output_length_chars", 200))
    len_cfg = guardrails.get("length_sanity", {})
    min_ratio = float(len_cfg.get("min_ratio_vs_target", 0.6))
    max_ratio = float(len_cfg.get("max_ratio_vs_target", 1.6))
    g_cfg = guardrails.get("grounding", {}).get("laundering_grounding", {})
    min_jaccard = float(g_cfg.get("min_jaccard", 0.20))
    paraphrase_temp = float(sampling.get("paraphrase_temperature", 0.7))
    max_tokens = int(sampling.get("max_tokens_output", 2000))

    tracker = ProgressTracker(
        task_id=cell_id,
        progress_path=progress_path,
        total_target=len(todo) + len(completed),
        completed=len(completed),
    )

    counts = {"accepted": 0, "refused": 0, "length_flagged": 0,
              "grounding_flagged": 0, "errored": 0}
    write_lock = threading.Lock()
    start = time.time()

    for p in (launder_path, refusal_log, length_log, grounding_log):
        p.parent.mkdir(parents=True, exist_ok=True)

    def handle(idx: int, parent_rec: dict) -> None:
        parent_id = parent_rec["id"]
        claim_id = parent_rec.get("claim_id") or parent_rec.get("parent_id") or parent_id
        v0_record_id = parent_rec.get("meta", {}).get("v0_record_id") or (
            parent_id if round_n == 1 else parent_rec.get("v0_record_id", parent_id)
        )

        record_id = _deterministic_id(prompt_key, v0_source, benchmark,
                                      chain_key, round_n, parent_id)
        parent_title = (parent_rec.get("title") or "").strip()
        parent_body = (parent_rec.get("body") or "").strip()
        input_wc = len(parent_body.split()) if parent_body else 0
        target_wc = input_wc

        prompt = _build_paraphrase_prompt(prompt_template, parent_title, parent_body)
        ts = _now()
        try:
            result = generator.generate(
                prompt, max_tokens=max_tokens, temperature=paraphrase_temp
            )
        except Exception as exc:
            err_rec = {
                "id": record_id, "parent_id": parent_id, "claim_id": claim_id,
                "benchmark": benchmark, "v0_source": v0_source,
                "chain": chain_key, "round": round_n, "prompt": prompt_key,
                "provider": provider, "model_used": model,
                "status": "error",
                "error_type": type(exc).__name__,
                "error_msg": str(exc)[:300],
                "ts": ts,
            }
            with write_lock:
                append_checkpoint(checkpoint_path, err_rec)
                counts["errored"] += 1
                tracker.add_failed(1)
            print(f"  [{cell_id}] {idx+1}/{len(todo)} ERROR {parent_id}: {type(exc).__name__}")
            return

        title, body = _split_title_body(result.text)
        actual_wc = len(body.split())

        refused, refusal_marker = _refusal_check(body, refusal_patterns, min_chars)
        length_status = "ok"
        if target_wc > 0:
            length_status = _length_flag(actual_wc, target_wc, min_ratio, max_ratio)

        grounding_flag = False
        grounding_score: float | None = None
        if do_grounding and not refused:
            grounding_flag, grounding_score = _grounding_check(
                parent_body, body, min_jaccard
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
            "claim_id": claim_id,
            "benchmark": benchmark,
            "v0_source": v0_source,
            "chain": chain_key,
            "round": round_n,
            "prompt": prompt_key,
            "provider": provider,
            "model_used": model,
            "title": title,
            "body": body,
            "input_word_count": input_wc,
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
                "prompt_id": prompt_key,
                "input_record_id": parent_id,
                "v0_record_id": v0_record_id,
            },
            "ts": ts,
        }

        with write_lock:
            append_checkpoint(checkpoint_path, record)
            if status == "accepted":
                with launder_path.open("a") as fh:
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
        processed = (counts["accepted"] + counts["refused"] + counts["length_flagged"]
                     + counts["grounding_flagged"] + counts["errored"])
        rate = processed / max(elapsed, 1e-3)
        eta_min = (len(todo) - (idx + 1)) / max(rate, 1e-3) / 60
        g_str = f"{grounding_score:.3f}" if grounding_score is not None else "-"
        print(
            f"  [{cell_id}] {idx+1}/{len(todo)} {status:<15} {parent_id} "
            f"wc={actual_wc} g={g_str} ETA={eta_min:.0f}m"
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(handle, i, r) for i, r in enumerate(todo)]
        for fut in as_completed(futures):
            fut.result()

    tracker.flush()
    return {"already_done": len(completed), "attempted": len(todo), **counts}


def _cell_paths(benchmark: str, v0_source: str, prompt_key: str,
                chain_key: str, round_n: int) -> dict[str, Path]:
    base_results = (REPO_ROOT / "results" / "launder" / prompt_key / v0_source
                    / benchmark / chain_key / f"r{round_n}")
    base_data = (REPO_ROOT / "data" / "laundered" / prompt_key / v0_source
                 / benchmark / chain_key / f"r{round_n}")
    flat_tag = f"launder_{prompt_key}_{v0_source}_{benchmark}_{chain_key}_r{round_n}"
    return {
        "checkpoint": base_results / "checkpoint.jsonl",
        "progress":   base_results / "progress.json",
        "launder":    base_data / "launder.jsonl",
        "refusals":   REPO_ROOT / "results" / "refusals" / f"{flat_tag}.jsonl",
        "length":     REPO_ROOT / "results" / "length_anomalies" / f"{flat_tag}.jsonl",
        "grounding":  REPO_ROOT / "results" / "laundering_grounding_flags" / f"{flat_tag}.jsonl",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="v5 paraphrase laundering.")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="Subset of benchmark keys (default: all in datasets.yaml).")
    parser.add_argument("--v0_sources", nargs="+", default=None,
                        help="Subset of v0_generators keys (anchor, gpt, gemini).")
    parser.add_argument("--chains", nargs="+", default=None,
                        help="Subset of chains (cf, pm, wf).")
    parser.add_argument("--rounds", nargs="+", type=int, default=None,
                        help="Subset of rounds (1, 2, 3). R(n) needs R(n-1) accepted.")
    parser.add_argument("--prompts", nargs="+", default=None,
                        help="Subset of prompt keys (v1_minimal, v2_preservation).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N input articles per cell (smoke knob).")
    parser.add_argument("--rerun", action="store_true",
                        help="Discard existing checkpoints / outputs for selected cells.")
    parser.add_argument("--rerun-errors", action="store_true",
                        help="Surgical retry: clear only status=error rows from checkpoint and retry those parent_ids. Keeps accepted/refused/flagged rows intact.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent API requests per cell (default 4).")
    parser.add_argument("--no-grounding", dest="grounding", action="store_false",
                        help="Skip laundering grounding check (NE-Jaccard vs parent).")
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

    v0_generators = models_cfg["v0_generators"]
    # "ar" is the Phase 2 AI-real source produced by 31_generate_ar.py (test
    # split). "ar_train" is the adversarial-training-control AI-real source
    # produced by 32_generate_ar_train.py (train split). Both are valid
    # laundering inputs (data/v0/{ar,ar_train}/{benchmark}/af.jsonl) but are not
    # v0_generators, so they must be requested explicitly and are never part of
    # the default run.
    valid_v0 = list(v0_generators.keys()) + ["ar", "ar_train"]
    if args.v0_sources:
        bad = [k for k in args.v0_sources if k not in valid_v0]
        if bad:
            print(f"Unknown v0_sources: {bad}. Available: {valid_v0}", file=sys.stderr)
            return 2
        v0_keys = args.v0_sources
    else:
        v0_keys = list(v0_generators.keys())

    chains_def = chains_cfg["chains"]
    if args.chains:
        bad = [c for c in args.chains if c not in chains_def]
        if bad:
            print(f"Unknown chains: {bad}. Available: {list(chains_def)}", file=sys.stderr)
            return 2
        chain_keys = args.chains
    else:
        chain_keys = list(chains_def.keys())

    rounds = tuple(sorted(args.rounds)) if args.rounds else ROUNDS
    for r in rounds:
        if r not in ROUNDS:
            print(f"Unknown round: {r}. Must be one of {ROUNDS}", file=sys.stderr)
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

    sampling = chains_cfg.get("sampling", {})

    print(f"Laundering matrix:")
    print(f"  benchmarks: {benchmark_keys}")
    print(f"  v0_sources: {v0_keys}")
    print(f"  chains:     {chain_keys}")
    print(f"  rounds:     {rounds}")
    print(f"  prompts:    {prompt_keys}")
    if args.limit is not None:
        print(f"  --limit {args.limit} (smoke test mode)")
    if not args.grounding:
        print("  --no-grounding (grounding check skipped)")

    grand_totals: dict[str, int] = {"already_done": 0, "attempted": 0, "accepted": 0,
                                    "refused": 0, "length_flagged": 0,
                                    "grounding_flagged": 0, "errored": 0}

    for benchmark in benchmark_keys:
        for prompt_key in prompt_keys:
            for chain_key in chain_keys:
                chain_cfg = chains_def[chain_key]
                if prompt_key not in chain_cfg.get("prompts", []):
                    continue
                round_defs = {rd["round"]: rd for rd in chain_cfg["rounds"]}
                for v0_source in v0_keys:
                    v0_af_path = (REPO_ROOT / "data" / "v0" / v0_source
                                  / benchmark / "af.jsonl")
                    if not v0_af_path.exists():
                        print(f"\n[{prompt_key}/{v0_source}/{benchmark}/{chain_key}] "
                              f"SKIP: no V0 AF at {v0_af_path.relative_to(REPO_ROOT)}")
                        continue
                    v0_records = _accepted_records(v0_af_path)
                    if not v0_records:
                        print(f"\n[{prompt_key}/{v0_source}/{benchmark}/{chain_key}] "
                              f"SKIP: 0 accepted V0 records")
                        continue

                    for round_n in rounds:
                        if round_n not in round_defs:
                            continue
                        round_cfg = round_defs[round_n]
                        provider = round_cfg["provider"]
                        model = round_cfg["model"]
                        prompt_template = prompt_defs[prompt_key]["text"]

                        if round_n == 1:
                            input_records = v0_records
                        else:
                            prev_paths = _cell_paths(benchmark, v0_source, prompt_key,
                                                     chain_key, round_n - 1)
                            input_records = _accepted_records(prev_paths["launder"])
                            if not input_records:
                                print(f"\n[r{round_n} {prompt_key}/{v0_source}/"
                                      f"{benchmark}/{chain_key}] "
                                      f"SKIP: 0 accepted R{round_n-1} records")
                                continue

                        out_dirs = _cell_paths(benchmark, v0_source, prompt_key,
                                               chain_key, round_n)

                        print(f"\n  -> r{round_n} {prompt_key}/{v0_source}/{benchmark}/"
                              f"{chain_key} ({provider}/{model}) n={len(input_records)}")

                        cell_counts = _process_cell(
                            benchmark=benchmark,
                            v0_source=v0_source,
                            prompt_key=prompt_key,
                            chain_key=chain_key,
                            round_n=round_n,
                            provider=provider,
                            model=model,
                            prompt_template=prompt_template,
                            input_records=input_records,
                            guardrails=guardrails_cfg,
                            sampling=sampling,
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
