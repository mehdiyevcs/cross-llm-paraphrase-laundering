"""Sanity-check API connectivity for every provider used by v3.0.

Runs one cheap completion per provider against the sanity_check model
declared in configs/models.yaml. Prints a per-provider pass/fail line
and exits non-zero if any provider fails, so this script is safe to
call from a Makefile or CI target before any real generation run.

Usage
-----
    .venv/bin/python scripts/00_check_keys.py

Covered providers (v3.0): anthropic, openai, google, deepseek, deepinfra.
Groq and Cerebras are present in src/generators/ but not used by any v3.0
chain, so they are skipped by default. Pass --include-optional to test them.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.generators.registry import get_generator

V3_PROVIDERS = ["anthropic", "openai", "google", "deepseek", "deepinfra"]
OPTIONAL_PROVIDERS = ["groq", "cerebras"]

PROMPT = "Reply with exactly the word OK and nothing else."


def _load_sanity_models() -> dict[str, str]:
    with open(REPO_ROOT / "configs" / "models.yaml") as f:
        cfg = yaml.safe_load(f)
    return cfg["sanity_check"]


def _check(provider: str, model: str) -> tuple[bool, str]:
    try:
        gen = get_generator(provider, model=model)
        result = gen.generate(PROMPT, max_tokens=8, temperature=0.0)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    text = (result.text or "").strip()
    if not text:
        return False, "empty response"
    return True, f"ok ({result.input_tokens}+{result.output_tokens} tok)"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Also probe groq and cerebras (not used by v3.0 chains).",
    )
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    sanity_models = _load_sanity_models()

    providers = list(V3_PROVIDERS)
    if args.include_optional:
        providers += OPTIONAL_PROVIDERS

    failures: list[str] = []
    for provider in providers:
        model = sanity_models.get(provider)
        if model is None:
            print(f"  [{provider:>10}] SKIP  no sanity_check entry in models.yaml")
            continue
        ok, detail = _check(provider, model)
        tag = "PASS" if ok else "FAIL"
        print(f"  [{provider:>10}] {tag}  {model}  {detail}")
        if not ok:
            failures.append(provider)

    if failures:
        print(f"\n{len(failures)} provider(s) failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    print("\nall providers ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
