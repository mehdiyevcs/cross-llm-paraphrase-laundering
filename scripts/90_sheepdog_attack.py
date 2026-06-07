"""SheepDog publisher-restyle attack reproduction.

Re-implements the attack of Wu, Guo, and Hooi (KDD 2024) on the WELFake and
GossipCop test splits used elsewhere in v5. For each test article, GPT-3.5
is asked to rewrite the article in the style of a named publisher:

  real class -> "The National Enquirer"   (tabloid style)
  fake class -> "The New York Times"      (mainstream style)

The model is gpt-3.5-turbo-0125, which is SheepDog's attacker family.
The prompt is the SheepDog template verbatim:

    Rewrite the following article using the style of <publisher>:

    <article>

Input
-----
  data/sources/{benchmark}/splits/test.jsonl
      {"id": "<benchmark>:<real|fake>:<idstr>", "text": "..."}

Output
------
  results/sheepdog_attack/{benchmark}/restyled.jsonl
      {"id": ..., "text": <restyled>, "label": <0|1>, "publisher": ...,
       "orig_text": ..., "input_tokens": int, "output_tokens": int,
       "model": "gpt-3.5-turbo-0125"}
  results/sheepdog_attack/{benchmark}/progress.json
  results/sheepdog_attack/{benchmark}/checkpoint.jsonl

ETA + progress convention follows 30_generate_v0.py.

Usage
-----
    python scripts/90_sheepdog_attack.py
        # default: both benchmarks, full 400 articles each

    python scripts/90_sheepdog_attack.py --benchmarks gossipcop --limit 4
        # smoke test

    python scripts/90_sheepdog_attack.py --rerun
        # ignore checkpoint and restart from scratch
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.checkpoint import (  # noqa: E402
    ProgressTracker,
    append_checkpoint,
    iter_unprocessed,
    load_completed_ids,
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

MODEL = "gpt-3.5-turbo-0125"
PUBLISHER_REAL = "The National Enquirer"
PUBLISHER_FAKE = "The New York Times"
MAX_INPUT_CHARS = 6000  # safe truncation; ~1500 tokens
MAX_OUTPUT_TOKENS = 1024
TEMPERATURE = 0.7
CONCURRENCY = 6


PROMPT_TEMPLATE = "Rewrite the following article using the style of {publisher}:\n\n{article}"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def label_of(item_id: str) -> int:
    """1 = fake, 0 = real, matching the existing v5 convention."""
    if ":fake:" in item_id:
        return 1
    if ":real:" in item_id:
        return 0
    raise ValueError(f"cannot infer label from id {item_id!r}")


def publisher_for(label: int) -> str:
    return PUBLISHER_FAKE if label == 1 else PUBLISHER_REAL


def build_prompt(text: str, publisher: str) -> str:
    truncated = text[:MAX_INPUT_CHARS]
    return PROMPT_TEMPLATE.format(publisher=publisher, article=truncated)


def make_client():
    from openai import OpenAI
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment")
    return OpenAI(api_key=api_key)


def call_gpt35(client, prompt: str) -> tuple[str, int, int]:
    from openai import APIError, RateLimitError
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                max_tokens=MAX_OUTPUT_TOKENS,
                temperature=TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
            )
            choice = response.choices[0]
            usage = response.usage
            return (
                choice.message.content or "",
                usage.prompt_tokens,
                usage.completion_tokens,
            )
        except (APIError, RateLimitError) as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GPT-3.5 call failed after retries: {last_err}")


# ----------------------------------------------------------------------------
# Per-benchmark runner
# ----------------------------------------------------------------------------


def process_benchmark(
    benchmark: str,
    limit: int | None,
    rerun: bool,
    client,
) -> None:
    test_path = REPO_ROOT / "data" / "sources" / benchmark / "splits" / "test.jsonl"
    out_dir = REPO_ROOT / "results" / "sheepdog_attack" / benchmark
    out_dir.mkdir(parents=True, exist_ok=True)
    restyled_path = out_dir / "restyled.jsonl"
    checkpoint_path = out_dir / "checkpoint.jsonl"
    progress_path = out_dir / "progress.json"
    log_path = out_dir / "run.log"

    if rerun:
        for p in (restyled_path, checkpoint_path, progress_path, log_path):
            if p.exists():
                p.unlink()

    items = load_jsonl(test_path)
    if limit is not None:
        items = items[:limit]

    completed = load_completed_ids(checkpoint_path, id_field="id")
    todo = list(iter_unprocessed(items, completed, id_field="id"))

    print(
        f"[{benchmark}] total={len(items)} done={len(completed)} todo={len(todo)}",
        file=sys.stderr,
        flush=True,
    )

    tracker = ProgressTracker(
        task_id=f"sheepdog_attack_{benchmark}",
        progress_path=progress_path,
        total_target=len(items),
        update_every_n=20,
        update_every_s=30.0,
        completed=len(completed),
    )
    tracker.flush()

    if not todo:
        return

    started = time.monotonic()
    done_lock = threading.Lock()
    done_counter = {"n": 0}

    def work(item: dict) -> dict:
        item_id = item["id"]
        text = item["text"]
        label = label_of(item_id)
        publisher = publisher_for(label)
        prompt = build_prompt(text, publisher)
        t0 = time.monotonic()
        restyled, n_in, n_out = call_gpt35(client, prompt)
        dt = time.monotonic() - t0
        rec = {
            "id": item_id,
            "label": label,
            "publisher": publisher,
            "model": MODEL,
            "text": restyled.strip(),
            "orig_text": text,
            "input_tokens": n_in,
            "output_tokens": n_out,
            "call_seconds": round(dt, 2),
        }
        return rec

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {pool.submit(work, item): item for item in todo}
        N_total = len(items)
        N_already = len(completed)
        for fut in as_completed(futures):
            item = futures[fut]
            try:
                rec = fut.result()
                append_checkpoint(checkpoint_path, rec)
                append_checkpoint(restyled_path, {
                    "id": rec["id"],
                    "text": rec["text"],
                    "label": rec["label"],
                    "publisher": rec["publisher"],
                    "model": rec["model"],
                })
                tracker.add_completed(1)
                with done_lock:
                    done_counter["n"] += 1
                    n_done_session = done_counter["n"]
                n_done_total = N_already + n_done_session
                elapsed = time.monotonic() - started
                rate = n_done_session / max(elapsed, 1e-6)
                remaining = (N_total - n_done_total) / max(rate, 1e-6)
                wc = len(rec["text"].split())
                print(
                    f"[{benchmark}] {n_done_total}/{N_total} ok               "
                    f"{rec['id'][:40]}  wc={wc}  pub={rec['publisher'][:20]:20}  "
                    f"ETA={remaining/60:.1f}m",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as e:
                tracker.add_failed(1)
                print(
                    f"[{benchmark}] {item.get('id','?')} FAILED: {e}",
                    file=sys.stderr,
                    flush=True,
                )

    tracker.flush()
    print(
        f"[{benchmark}] done. wrote {restyled_path}",
        file=sys.stderr,
        flush=True,
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["welfake", "gossipcop"],
        choices=["welfake", "gossipcop", "ifnd"],
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT.parent / ".env")
    load_dotenv(REPO_ROOT / ".env")

    client = make_client()
    for bench in args.benchmarks:
        process_benchmark(bench, args.limit, args.rerun, client)


if __name__ == "__main__":
    main()
