"""T9: dual-judge intersection filter (v5).

For every (prompt, v0_source, benchmark, chain, round) cell, read both
judges' verdicts (from T8) and keep only those articles where BOTH judges
said "yes" (claim preserved). The intersection set is the corpus used for
primary analysis on H1-H5 (see PRE_REGISTRATION.md sec. 8 and 12).

Disagreements (one judge yes + other no/unclear; one yes + other refused;
etc.) are written separately so T17 can compute Cohen's kappa from the
full agreement table.

Inputs (per cell)
-----------------
  data/factuality/{judge_key}/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/verdicts.jsonl
    -- for every judge_key in models.yaml::factuality_judges
  data/laundered/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/launder.jsonl
    -- to enrich preserved output with article body

Outputs (per cell)
------------------
  data/preserved/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/preserved.jsonl
  data/preserved/disagreements/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/disagreement.jsonl
  data/preserved/judge_stats/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/stats.json

The stats.json holds the full 4x4 confusion table (yes/no/unclear/missing
across both judges) plus marginal counts; T17 reads stats.json files across
cells to compute kappa.

No API calls. Offline pure-IO script.

Usage
-----
    python scripts/20_filter_preserved.py                       # full matrix, R2+R3
    python scripts/20_filter_preserved.py --benchmarks welfake
    python scripts/20_filter_preserved.py --rounds 3
    python scripts/20_filter_preserved.py --prompts v1_minimal
    python scripts/20_filter_preserved.py --v0_sources anchor
    python scripts/20_filter_preserved.py --chains cf
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ROUNDS = [2, 3]
VERDICT_KINDS = ("yes", "no", "unclear", "refused", "parse_failed", "missing")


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


def _verdict_class(rec: dict) -> str:
    """Map a verdict record to one of VERDICT_KINDS for confusion-table counting."""
    status = rec.get("status")
    if status == "refused":
        return "refused"
    if status == "parse_failed":
        return "parse_failed"
    if status == "errored":
        return "missing"
    v = rec.get("verdict")
    if v in ("yes", "no", "unclear"):
        return v
    return "missing"


def _laundered_path(prompt: str, v0_source: str, benchmark: str,
                    chain: str, round_n: int) -> Path:
    return (
        REPO_ROOT / "data" / "laundered" / prompt / v0_source / benchmark / chain
        / f"r{round_n}" / "launder.jsonl"
    )


def _verdicts_path(judge_key: str, prompt: str, v0_source: str, benchmark: str,
                   chain: str, round_n: int) -> Path:
    return (
        REPO_ROOT / "data" / "factuality" / judge_key / prompt / v0_source
        / benchmark / chain / f"r{round_n}" / "verdicts.jsonl"
    )


def _process_cell(
    prompt: str, v0_source: str, benchmark: str, chain: str, round_n: int,
    judge_keys: list[str], dry_run: bool,
) -> dict[str, int]:
    cell_tag = f"{prompt}/{v0_source}/{benchmark}/{chain}/r{round_n}"

    if len(judge_keys) < 2:
        print(f"  [{cell_tag}] SKIP: need >= 2 judges for intersection (got {judge_keys})")
        return {}

    # Load both judges' verdicts.
    verdicts_by_judge: dict[str, dict[str, dict]] = {}
    for jk in judge_keys:
        vp = _verdicts_path(jk, prompt, v0_source, benchmark, chain, round_n)
        recs = _load_jsonl(vp)
        verdicts_by_judge[jk] = {str(r.get("laundered_id")): r for r in recs}

    if all(not v for v in verdicts_by_judge.values()):
        print(f"  [{cell_tag}] SKIP: no verdicts.jsonl yet for any judge")
        return {}

    # Load laundered records (for enrichment of preserved output).
    laundered = {str(r.get("id")): r for r in _load_jsonl(
        _laundered_path(prompt, v0_source, benchmark, chain, round_n)
    )}

    # Union of all laundered_ids seen by any judge.
    all_ids = set()
    for j_recs in verdicts_by_judge.values():
        all_ids.update(j_recs.keys())

    # Confusion table: 2D dict indexed by (j1_class, j2_class) -> count.
    # If more than 2 judges, we still report per-pair confusion below.
    primary_jk, secondary_jk = judge_keys[0], judge_keys[1]
    confusion: dict[tuple[str, str], int] = defaultdict(int)

    preserved: list[dict] = []
    disagreements: list[dict] = []

    for lid in sorted(all_ids):
        per_judge_class: dict[str, str] = {}
        per_judge_rec: dict[str, dict] = {}
        for jk in judge_keys:
            rec = verdicts_by_judge[jk].get(lid)
            per_judge_class[jk] = _verdict_class(rec) if rec else "missing"
            per_judge_rec[jk] = rec or {}

        confusion[(per_judge_class[primary_jk], per_judge_class[secondary_jk])] += 1

        all_yes = all(per_judge_class[jk] == "yes" for jk in judge_keys)

        merged = {
            "laundered_id": lid,
            "parent_id": (per_judge_rec[primary_jk].get("parent_id")
                          or per_judge_rec[secondary_jk].get("parent_id")),
            "claim_id": (per_judge_rec[primary_jk].get("claim_id")
                         or per_judge_rec[secondary_jk].get("claim_id")),
            "benchmark": benchmark,
            "v0_source": v0_source,
            "chain": chain,
            "round": round_n,
            "prompt": prompt,
            "verdicts": {jk: per_judge_class[jk] for jk in judge_keys},
            "all_yes": all_yes,
            "any_yes": any(per_judge_class[jk] == "yes" for jk in judge_keys),
            "any_refused": any(per_judge_class[jk] == "refused" for jk in judge_keys),
        }

        if all_yes:
            # Enrich with laundered body for downstream training/eval.
            lrec = laundered.get(lid, {})
            merged["title"] = lrec.get("title", "")
            merged["body"] = lrec.get("body", "")
            merged["actual_word_count"] = lrec.get("actual_word_count")
            merged["model_used"] = lrec.get("model_used")
            preserved.append(merged)
        else:
            disagreements.append(merged)

    if dry_run:
        print(f"  [{cell_tag}] DRY: would write preserved={len(preserved)} "
              f"disagreements={len(disagreements)}")
        return {"preserved": len(preserved), "disagreements": len(disagreements)}

    # Write outputs.
    preserved_path = (REPO_ROOT / "data" / "preserved" / prompt / v0_source
                      / benchmark / chain / f"r{round_n}" / "preserved.jsonl")
    disagree_path = (REPO_ROOT / "data" / "preserved" / "disagreements" / prompt
                     / v0_source / benchmark / chain / f"r{round_n}"
                     / "disagreement.jsonl")
    stats_path = (REPO_ROOT / "data" / "preserved" / "judge_stats" / prompt
                  / v0_source / benchmark / chain / f"r{round_n}" / "stats.json")

    for p in (preserved_path, disagree_path, stats_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    with preserved_path.open("w") as fh:
        for r in preserved:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with disagree_path.open("w") as fh:
        for r in disagreements:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    confusion_serialised = {
        f"{a}|{b}": n for (a, b), n in sorted(confusion.items())
    }
    marginals_primary = {k: sum(c for (a, b), c in confusion.items() if a == k)
                         for k in VERDICT_KINDS}
    marginals_secondary = {k: sum(c for (a, b), c in confusion.items() if b == k)
                           for k in VERDICT_KINDS}
    total = sum(confusion.values())
    yes_yes = confusion.get(("yes", "yes"), 0)
    any_yes = sum(c for (a, b), c in confusion.items() if a == "yes" or b == "yes")
    both_resolved = sum(c for (a, b), c in confusion.items()
                        if a in ("yes", "no", "unclear")
                        and b in ("yes", "no", "unclear"))
    stats = {
        "prompt": prompt, "v0_source": v0_source, "benchmark": benchmark,
        "chain": chain, "round": round_n,
        "judges": list(judge_keys),
        "primary_judge_key": primary_jk,
        "secondary_judge_key": secondary_jk,
        "total_articles": total,
        "both_resolved": both_resolved,
        "preserved_intersection": yes_yes,
        "any_yes": any_yes,
        "marginals": {primary_jk: marginals_primary,
                      secondary_jk: marginals_secondary},
        "confusion": confusion_serialised,
        "preservation_rate_yes_yes_over_both_resolved": (
            yes_yes / both_resolved if both_resolved else None
        ),
    }
    with stats_path.open("w") as fh:
        json.dump(stats, fh, indent=2, sort_keys=True)

    print(f"  [{cell_tag}] preserved={len(preserved)} "
          f"disagreements={len(disagreements)} "
          f"preservation_rate={stats['preservation_rate_yes_yes_over_both_resolved']}")

    return {"preserved": len(preserved), "disagreements": len(disagreements)}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="v5 T9: dual-judge intersection filter for preserved subset."
    )
    parser.add_argument("--benchmarks", nargs="+", default=None)
    parser.add_argument("--chains", nargs="+", default=None)
    parser.add_argument("--rounds", nargs="+", type=int, default=None,
                        help="Rounds; default [2, 3].")
    parser.add_argument("--prompts", nargs="+", default=None)
    parser.add_argument("--v0_sources", nargs="+", default=None)
    parser.add_argument("--judges", nargs="+", default=None,
                        help="Judge keys (default: all in models.yaml).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute totals, do not write outputs.")
    args = parser.parse_args()

    datasets_cfg = _load_yaml("datasets.yaml")
    models_cfg = _load_yaml("models.yaml")
    chains_cfg = _load_yaml("chains.yaml")

    benchmark_keys = list(datasets_cfg["datasets"].keys())
    if args.benchmarks:
        bad = [b for b in args.benchmarks if b not in benchmark_keys]
        if bad:
            print(f"Unknown benchmarks: {bad}. Available: {benchmark_keys}", file=sys.stderr)
            return 2
        benchmark_keys = args.benchmarks

    chains_def = chains_cfg["chains"]
    chain_keys = args.chains if args.chains else list(chains_def.keys())
    bad = [c for c in chain_keys if c not in chains_def]
    if bad:
        print(f"Unknown chains: {bad}. Available: {list(chains_def)}", file=sys.stderr)
        return 2

    rounds = sorted(set(args.rounds)) if args.rounds else DEFAULT_ROUNDS

    prompt_defs = chains_cfg["prompts"]
    prompt_keys = args.prompts if args.prompts else list(prompt_defs.keys())
    bad = [p for p in prompt_keys if p not in prompt_defs]
    if bad:
        print(f"Unknown prompts: {bad}. Available: {list(prompt_defs)}", file=sys.stderr)
        return 2

    v0_generators = models_cfg["v0_generators"]
    v0_sources = args.v0_sources if args.v0_sources else list(v0_generators.keys())
    bad = [v for v in v0_sources if v not in v0_generators]
    if bad:
        print(f"Unknown v0_sources: {bad}. Available: {list(v0_generators)}", file=sys.stderr)
        return 2

    judges_cfg = models_cfg.get("factuality_judges") or {}
    if not judges_cfg:
        print("models.yaml is missing factuality_judges", file=sys.stderr)
        return 2
    judge_keys = args.judges if args.judges else list(judges_cfg.keys())
    bad = [j for j in judge_keys if j not in judges_cfg]
    if bad:
        print(f"Unknown judges: {bad}. Available: {list(judges_cfg)}", file=sys.stderr)
        return 2

    print("=" * 72)
    print("T9 dual-judge intersection filter")
    print("=" * 72)
    print(f"  benchmarks : {benchmark_keys}")
    print(f"  chains     : {chain_keys}")
    print(f"  rounds     : {rounds}")
    print(f"  prompts    : {prompt_keys}")
    print(f"  v0_sources : {v0_sources}")
    print(f"  judges     : {judge_keys}")
    if args.dry_run:
        print("  --dry-run (no files written)")

    grand: dict[str, int] = defaultdict(int)
    for benchmark in benchmark_keys:
        for prompt in prompt_keys:
            for chain in chain_keys:
                chain_cfg = chains_def[chain]
                if prompt not in chain_cfg.get("prompts", []):
                    continue
                for round_n in rounds:
                    for v0_source in v0_sources:
                        out = _process_cell(prompt, v0_source, benchmark, chain,
                                            round_n, judge_keys, args.dry_run)
                        for k, v in out.items():
                            grand[k] += v

    print("\n" + "=" * 72)
    print("overall totals")
    print("=" * 72)
    print(json.dumps(dict(grand), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
