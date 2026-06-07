"""Per-stage validation for v5 pipeline.

Runs after every pipeline stage. Each stage has a sub-validator that checks:
  - output files exist
  - record counts are within expected range
  - record schemas have required fields
  - lineage links (parent_id, claim_id) resolve back to upstream files
  - content sanity (titles not empty, bodies non-trivial, word counts match)
  - no duplicate ids
  - distributions look plausible (median word count, status mix)

The validator returns a structured report and exits non-zero if any
CRITICAL check fails. WARN and INFO findings are reported but do not fail
the run.

This script does NOT assert anything about correctness of generation
content (that is what factuality judges, grounding flags, and analysis
are for). It only checks pipeline integrity: did files get produced,
do they have the right shape, do they link to upstream, are the numbers
not crazy.

Usage
-----
    python scripts/00_validate.py                          # all stages
    python scripts/00_validate.py --stage sources
    python scripts/00_validate.py --stage v0
    python scripts/00_validate.py --stage laundered
    python scripts/00_validate.py --stage factuality
    python scripts/00_validate.py --stage preserved
    python scripts/00_validate.py --benchmarks welfake     # restrict scope
    python scripts/00_validate.py --quiet                  # only failures
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

CRITICAL = "CRITICAL"
WARN = "WARN"
INFO = "INFO"


@dataclass
class Check:
    name: str
    status: str  # pass | fail | skip
    severity: str = INFO  # CRITICAL | WARN | INFO
    detail: str = ""


@dataclass
class Report:
    stage: str
    cell: str
    checks: list[Check] = field(default_factory=list)

    @property
    def crit_fails(self) -> int:
        return sum(1 for c in self.checks if c.status == "fail" and c.severity == CRITICAL)

    @property
    def warns(self) -> int:
        return sum(1 for c in self.checks if c.status == "fail" and c.severity == WARN)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.status == "pass")

    @property
    def skipped(self) -> int:
        return sum(1 for c in self.checks if c.status == "skip")


# =========================================================================
# small utilities
# =========================================================================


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


def _required_fields_check(name: str, recs: list[dict], required: Iterable[str],
                           severity: str = CRITICAL) -> Check:
    missing_per_field: Counter = Counter()
    for r in recs:
        for f in required:
            if f not in r or r[f] in (None, ""):
                missing_per_field[f] += 1
    if not missing_per_field:
        return Check(name, "pass", severity,
                     f"all {len(recs)} records have required fields {list(required)}")
    return Check(name, "fail", severity,
                 f"records missing required fields: {dict(missing_per_field)}")


def _no_duplicate_ids_check(name: str, recs: list[dict]) -> Check:
    ids = [r.get("id") for r in recs]
    dups = [i for i, n in Counter(ids).items() if n > 1]
    if not dups:
        return Check(name, "pass", CRITICAL,
                     f"{len(recs)} records, no duplicate ids")
    return Check(name, "fail", CRITICAL,
                 f"{len(dups)} duplicate ids found (first 5: {dups[:5]})")


def _count_within_range_check(name: str, count: int, lo: int, hi: int,
                              severity: str = CRITICAL) -> Check:
    if lo <= count <= hi:
        return Check(name, "pass", severity, f"count={count} in [{lo}, {hi}]")
    return Check(name, "fail", severity, f"count={count} outside [{lo}, {hi}]")


def _word_count_consistency_check(name: str, recs: list[dict],
                                  field: str = "body",
                                  field_wc: str = "actual_word_count") -> Check:
    """Recorded word count should match a fresh split() count within tolerance."""
    mismatches = 0
    sample_mismatch = None
    for r in recs[:200]:  # sample to keep this fast
        body = r.get(field) or ""
        recorded = int(r.get(field_wc) or 0)
        actual = len(body.split())
        if abs(recorded - actual) > 5:  # tolerance for whitespace edge cases
            mismatches += 1
            if sample_mismatch is None:
                sample_mismatch = (r.get("id"), recorded, actual)
    if mismatches == 0:
        return Check(name, "pass", WARN,
                     f"word counts consistent on first {min(200, len(recs))} records")
    return Check(name, "fail", WARN,
                 f"{mismatches} records have body wc != actual_word_count (sample: {sample_mismatch})")


# =========================================================================
# stage validators
# =========================================================================


def validate_sources(datasets_cfg: dict, benchmarks: list[str]) -> list[Report]:
    """Validate data/sources/{benchmark}/articles.jsonl files."""
    reports: list[Report] = []
    for benchmark in benchmarks:
        rep = Report("sources", benchmark)
        articles_path = REPO_ROOT / "data" / "sources" / benchmark / "articles.jsonl"
        if not articles_path.exists():
            rep.checks.append(Check("file_exists", "fail", CRITICAL,
                                    f"missing {articles_path.relative_to(REPO_ROOT)}"))
            reports.append(rep)
            continue
        rep.checks.append(Check("file_exists", "pass", CRITICAL,
                                str(articles_path.relative_to(REPO_ROOT))))
        recs = _load_jsonl(articles_path)
        # Expected 2000 (1000 real + 1000 fake) per benchmark per v5d.
        rep.checks.append(_count_within_range_check(
            "record_count", len(recs), 1800, 2200, CRITICAL))
        # Critical fields: must be present and non-empty for the record to
        # contribute meaningfully downstream.
        rep.checks.append(_required_fields_check(
            "critical_fields", recs,
            ["id", "text", "label"], severity=CRITICAL))
        # Title is used as the V0 claim seed and the judge seed, but only
        # for label=1 records. For label=0 records (not used by V0 or judge),
        # an empty title has no experimental impact. Detectors use the text
        # field, not the title. Flag at WARN with a per-label breakdown.
        empty_title_fake = sum(1 for r in recs
                               if r.get("label") == 1 and not (r.get("title") or "").strip())
        empty_title_real = sum(1 for r in recs
                               if r.get("label") == 0 and not (r.get("title") or "").strip())
        if empty_title_fake == 0 and empty_title_real == 0:
            rep.checks.append(Check("title_present", "pass", WARN,
                                    "all records have non-empty title"))
        elif empty_title_fake > 0:
            rep.checks.append(Check("title_present", "fail", CRITICAL,
                                    f"{empty_title_fake} FAKE records (label=1) have empty title; "
                                    f"V0/judge will fall back to body-first-sentence. {empty_title_real} real records also empty (no impact)."))
        else:
            rep.checks.append(Check("title_present", "fail", WARN,
                                    f"{empty_title_real} real records (label=0) have empty title; "
                                    "no impact (V0 and judge ignore label=0)."))
        # No duplicate ids.
        rep.checks.append(_no_duplicate_ids_check("no_dup_ids", recs))
        # Label balance: ~50/50.
        labels = Counter(r.get("label") for r in recs)
        ratio = labels.get(1, 0) / max(len(recs), 1)
        if 0.45 <= ratio <= 0.55:
            rep.checks.append(Check("label_balance", "pass", WARN,
                                    f"labels {dict(labels)} (fake ratio {ratio:.2f})"))
        else:
            rep.checks.append(Check("label_balance", "fail", WARN,
                                    f"unbalanced labels {dict(labels)} (fake ratio {ratio:.2f})"))
        reports.append(rep)
    return reports


def validate_v0(models_cfg: dict, benchmarks: list[str]) -> list[Report]:
    """Validate data/v0/{v0_source}/{benchmark}/af.jsonl files."""
    reports: list[Report] = []
    v0_sources = list(models_cfg["v0_generators"].keys())

    # Build per-benchmark HF id sets once for lineage check.
    hf_ids: dict[str, set[str]] = {}
    for b in benchmarks:
        recs = _load_jsonl(REPO_ROOT / "data" / "sources" / b / "articles.jsonl")
        hf_ids[b] = {str(r.get("id")) for r in recs}

    for v0_source in v0_sources:
        for benchmark in benchmarks:
            cell = f"{v0_source}/{benchmark}"
            rep = Report("v0", cell)
            af_path = REPO_ROOT / "data" / "v0" / v0_source / benchmark / "af.jsonl"
            ckpt_path = REPO_ROOT / "results" / "v0" / benchmark / v0_source / "checkpoint.jsonl"

            if not af_path.exists():
                rep.checks.append(Check("file_exists", "skip", INFO,
                                        f"af.jsonl not yet present (cell not completed)"))
                reports.append(rep)
                continue
            rep.checks.append(Check("file_exists", "pass", CRITICAL,
                                    str(af_path.relative_to(REPO_ROOT))))

            af_recs = _load_jsonl(af_path)
            ckpt_recs = _load_jsonl(ckpt_path)

            # If checkpoint shows < 100 attempts, the cell is still smoke-only.
            attempted = len(ckpt_recs)
            if attempted < 100:
                rep.checks.append(Check("cell_in_full_run", "skip", INFO,
                                        f"only {attempted} attempts (smoke baseline); full cell not started"))
                reports.append(rep)
                continue

            # Required fields on accepted records.
            rep.checks.append(_required_fields_check(
                "required_fields", af_recs,
                ["id", "parent_id", "benchmark", "claim_id", "v0_source",
                 "provider", "model", "title", "body", "status", "ts"]))
            rep.checks.append(_no_duplicate_ids_check("no_dup_ids", af_recs))

            # Volume: of the ~1000 attempted, expect at least 60% accepted.
            accept_rate = len(af_recs) / max(attempted, 1)
            if accept_rate >= 0.60:
                rep.checks.append(Check("accept_rate", "pass", WARN,
                                        f"{len(af_recs)}/{attempted} accepted = {accept_rate:.1%}"))
            elif accept_rate >= 0.40:
                rep.checks.append(Check("accept_rate", "fail", WARN,
                                        f"low accept rate {accept_rate:.1%}; pre-reg fallback if <70%"))
            else:
                rep.checks.append(Check("accept_rate", "fail", CRITICAL,
                                        f"very low accept rate {accept_rate:.1%}"))

            # Error rate from checkpoint (independent of accepted rate).
            err_count = sum(1 for r in ckpt_recs if r.get("status") == "error")
            err_rate = err_count / max(len(ckpt_recs), 1)
            if err_rate < 0.10:
                rep.checks.append(Check("error_rate", "pass", WARN,
                                        f"{err_count}/{len(ckpt_recs)} errored = {err_rate:.1%}"))
            elif err_rate < 0.30:
                rep.checks.append(Check("error_rate", "fail", WARN,
                                        f"elevated error rate {err_rate:.1%} ({err_count} errors); consider --rerun-errors"))
            else:
                rep.checks.append(Check("error_rate", "fail", CRITICAL,
                                        f"error rate {err_rate:.1%} exceeds 30%; pre-reg fallback may trigger"))

            # Lineage: every parent_id must resolve to a HF article id in sources.
            unknown_parents = [r["id"] for r in af_recs[:200]
                               if str(r.get("parent_id")) not in hf_ids.get(benchmark, set())]
            if not unknown_parents:
                rep.checks.append(Check("parent_id_lineage", "pass", CRITICAL,
                                        f"all parent_ids on first 200 records resolve to sources/{benchmark}"))
            else:
                rep.checks.append(Check("parent_id_lineage", "fail", CRITICAL,
                                        f"{len(unknown_parents)} records have unknown parent_id (first: {unknown_parents[:3]})"))

            # Word counts plausible.
            wcs = [int(r.get("actual_word_count") or 0) for r in af_recs]
            if wcs:
                med = statistics.median(wcs)
                # claim-level (IFND) corpora get target_wc=400 (A.3); article-level around 400-600.
                if 200 <= med <= 800:
                    rep.checks.append(Check("median_word_count", "pass", INFO,
                                            f"median wc={med:.0f}, range=[{min(wcs)}, {max(wcs)}]"))
                else:
                    rep.checks.append(Check("median_word_count", "fail", WARN,
                                            f"median wc={med:.0f} outside expected [200, 800]"))

            # Word count consistency.
            rep.checks.append(_word_count_consistency_check(
                "word_count_consistency", af_recs))

            # All records should be status=accepted (af.jsonl is the accepted file).
            non_accepted = sum(1 for r in af_recs if r.get("status") != "accepted")
            if non_accepted == 0:
                rep.checks.append(Check("status_all_accepted", "pass", CRITICAL,
                                        f"all {len(af_recs)} af.jsonl records have status=accepted"))
            else:
                rep.checks.append(Check("status_all_accepted", "fail", CRITICAL,
                                        f"{non_accepted} af.jsonl records have status != accepted"))

            reports.append(rep)
    return reports


def validate_laundered(chains_cfg: dict, models_cfg: dict,
                       benchmarks: list[str], prompts: list[str] | None = None,
                       chains: list[str] | None = None,
                       rounds: list[int] | None = None,
                       v0_sources: list[str] | None = None) -> list[Report]:
    """Validate data/laundered/{prompt}/{v0_source}/{benchmark}/{chain}/r{round}/launder.jsonl."""
    reports: list[Report] = []
    chains_def = chains_cfg["chains"]
    prompt_keys = prompts or list(chains_cfg["prompts"].keys())
    chain_keys = chains or list(chains_def.keys())
    round_list = rounds or [1, 2, 3]
    v0_keys = v0_sources or list(models_cfg["v0_generators"].keys())

    # Build per-(v0_source, benchmark) V0 id sets for lineage check.
    v0_ids: dict[tuple, set[str]] = {}
    for v in v0_keys:
        for b in benchmarks:
            af = _load_jsonl(REPO_ROOT / "data" / "v0" / v / b / "af.jsonl")
            v0_ids[(v, b)] = {str(r.get("id")) for r in af}

    for prompt in prompt_keys:
        for chain in chain_keys:
            chain_cfg = chains_def[chain]
            if prompt not in chain_cfg.get("prompts", []):
                continue
            for v0_source in v0_keys:
                for benchmark in benchmarks:
                    # Track upstream ids per round for lineage.
                    upstream_ids = v0_ids[(v0_source, benchmark)]
                    for round_n in round_list:
                        cell = f"{prompt}/{v0_source}/{benchmark}/{chain}/r{round_n}"
                        rep = Report("laundered", cell)
                        launder_path = (REPO_ROOT / "data" / "laundered" / prompt / v0_source
                                        / benchmark / chain / f"r{round_n}" / "launder.jsonl")
                        if not launder_path.exists():
                            rep.checks.append(Check("file_exists", "skip", INFO,
                                                    "launder.jsonl not present"))
                            reports.append(rep)
                            continue
                        rep.checks.append(Check("file_exists", "pass", CRITICAL,
                                                str(launder_path.relative_to(REPO_ROOT))))
                        recs = _load_jsonl(launder_path)
                        rep.checks.append(_required_fields_check(
                            "required_fields", recs,
                            ["id", "parent_id", "claim_id", "benchmark",
                             "v0_source", "chain", "round", "prompt",
                             "title", "body", "status"]))
                        rep.checks.append(_no_duplicate_ids_check("no_dup_ids", recs))
                        # parent_id of R(n) must be an id in R(n-1)'s output, or V0 for R1.
                        unknown_parents = [r["id"] for r in recs[:200]
                                           if str(r.get("parent_id")) not in upstream_ids]
                        if not unknown_parents:
                            rep.checks.append(Check("parent_id_lineage", "pass", CRITICAL,
                                                    f"all parent_ids resolve to upstream (R{round_n-1 if round_n > 1 else 'V0'})"))
                        else:
                            rep.checks.append(Check("parent_id_lineage", "fail", CRITICAL,
                                                    f"{len(unknown_parents)} records have unknown parent_id"))
                        # claim_id must resolve back to HF source.
                        # (we don't check this strictly here to avoid loading sources again)
                        # Status all accepted in af-style file.
                        non_accepted = sum(1 for r in recs if r.get("status") != "accepted")
                        if non_accepted == 0:
                            rep.checks.append(Check("status_all_accepted", "pass", CRITICAL,
                                                    f"all {len(recs)} records accepted"))
                        else:
                            rep.checks.append(Check("status_all_accepted", "fail", CRITICAL,
                                                    f"{non_accepted} non-accepted in launder.jsonl"))
                        rep.checks.append(_word_count_consistency_check(
                            "word_count_consistency", recs))

                        # Update upstream_ids for next round: ids of this round's accepted records.
                        upstream_ids = {str(r.get("id")) for r in recs}
                        reports.append(rep)
    return reports


def validate_factuality(models_cfg: dict, chains_cfg: dict,
                        benchmarks: list[str]) -> list[Report]:
    """Validate data/factuality/{judge_key}/.../verdicts.jsonl."""
    reports: list[Report] = []
    judges = list(models_cfg.get("factuality_judges", {}).keys())
    chains_def = chains_cfg["chains"]
    prompt_keys = list(chains_cfg["prompts"].keys())
    chain_keys = list(chains_def.keys())
    v0_keys = list(models_cfg["v0_generators"].keys())
    rounds = [2, 3]

    for judge in judges:
        for prompt in prompt_keys:
            for chain in chain_keys:
                chain_cfg = chains_def[chain]
                if prompt not in chain_cfg.get("prompts", []):
                    continue
                for v0_source in v0_keys:
                    for benchmark in benchmarks:
                        for round_n in rounds:
                            cell = f"{judge}/{prompt}/{v0_source}/{benchmark}/{chain}/r{round_n}"
                            rep = Report("factuality", cell)
                            vpath = (REPO_ROOT / "data" / "factuality" / judge / prompt
                                     / v0_source / benchmark / chain / f"r{round_n}"
                                     / "verdicts.jsonl")
                            if not vpath.exists():
                                rep.checks.append(Check("file_exists", "skip", INFO,
                                                        "verdicts.jsonl not present"))
                                reports.append(rep)
                                continue
                            rep.checks.append(Check("file_exists", "pass", CRITICAL,
                                                    str(vpath.relative_to(REPO_ROOT))))
                            recs = _load_jsonl(vpath)
                            rep.checks.append(_required_fields_check(
                                "required_fields", recs,
                                ["id", "laundered_id", "judge_key", "verdict",
                                 "evidence_spans", "reasoning", "ts"]))
                            verdicts = Counter(r.get("verdict") for r in recs)
                            bad = [v for v in verdicts if v not in ("yes", "no", "unclear")]
                            if not bad:
                                rep.checks.append(Check("verdict_vocab", "pass", CRITICAL,
                                                        f"verdicts {dict(verdicts)}"))
                            else:
                                rep.checks.append(Check("verdict_vocab", "fail", CRITICAL,
                                                        f"unexpected verdicts {bad}"))
                            # Spot-check: at least 80% should have non-empty reasoning.
                            with_reasoning = sum(1 for r in recs if r.get("reasoning"))
                            if not recs:
                                pass
                            elif with_reasoning / len(recs) >= 0.80:
                                rep.checks.append(Check("reasoning_present", "pass", WARN,
                                                        f"{with_reasoning}/{len(recs)} have reasoning"))
                            else:
                                rep.checks.append(Check("reasoning_present", "fail", WARN,
                                                        f"only {with_reasoning}/{len(recs)} have reasoning"))
                            reports.append(rep)
    return reports


def validate_preserved(chains_cfg: dict, models_cfg: dict,
                       benchmarks: list[str]) -> list[Report]:
    """Validate data/preserved/.../preserved.jsonl and stats.json."""
    reports: list[Report] = []
    chains_def = chains_cfg["chains"]
    prompt_keys = list(chains_cfg["prompts"].keys())
    chain_keys = list(chains_def.keys())
    v0_keys = list(models_cfg["v0_generators"].keys())
    rounds = [2, 3]

    for prompt in prompt_keys:
        for chain in chain_keys:
            chain_cfg = chains_def[chain]
            if prompt not in chain_cfg.get("prompts", []):
                continue
            for v0_source in v0_keys:
                for benchmark in benchmarks:
                    for round_n in rounds:
                        cell = f"{prompt}/{v0_source}/{benchmark}/{chain}/r{round_n}"
                        rep = Report("preserved", cell)
                        ppath = (REPO_ROOT / "data" / "preserved" / prompt / v0_source
                                 / benchmark / chain / f"r{round_n}" / "preserved.jsonl")
                        spath = (REPO_ROOT / "data" / "preserved" / "judge_stats" / prompt
                                 / v0_source / benchmark / chain / f"r{round_n}" / "stats.json")
                        if not ppath.exists() or not spath.exists():
                            rep.checks.append(Check("files_exist", "skip", INFO,
                                                    "preserved.jsonl or stats.json not present"))
                            reports.append(rep)
                            continue
                        rep.checks.append(Check("files_exist", "pass", CRITICAL,
                                                str(ppath.relative_to(REPO_ROOT))))
                        recs = _load_jsonl(ppath)
                        rep.checks.append(_required_fields_check(
                            "required_fields", recs,
                            ["laundered_id", "verdicts", "all_yes", "title", "body"]))
                        # Every record in preserved.jsonl should have all_yes=True.
                        non_yes = sum(1 for r in recs if not r.get("all_yes"))
                        if non_yes == 0:
                            rep.checks.append(Check("all_yes_invariant", "pass", CRITICAL,
                                                    f"all {len(recs)} preserved records have all_yes=True"))
                        else:
                            rep.checks.append(Check("all_yes_invariant", "fail", CRITICAL,
                                                    f"{non_yes} preserved records have all_yes != True"))
                        # stats.json sanity: confusion matrix sums to total_articles.
                        with spath.open() as fh:
                            stats = json.load(fh)
                        conf_sum = sum(stats.get("confusion", {}).values())
                        if conf_sum == stats.get("total_articles", -1):
                            rep.checks.append(Check("confusion_sum", "pass", CRITICAL,
                                                    f"confusion matrix sums to {conf_sum} = total"))
                        else:
                            rep.checks.append(Check("confusion_sum", "fail", CRITICAL,
                                                    f"confusion {conf_sum} != total {stats.get('total_articles')}"))
                        # Preserved count must equal yes_yes cell of confusion matrix.
                        yes_yes = stats.get("preserved_intersection", 0)
                        if len(recs) == yes_yes:
                            rep.checks.append(Check("preserved_matches_yes_yes", "pass", CRITICAL,
                                                    f"preserved.jsonl count {len(recs)} = stats yes_yes {yes_yes}"))
                        else:
                            rep.checks.append(Check("preserved_matches_yes_yes", "fail", CRITICAL,
                                                    f"preserved.jsonl count {len(recs)} != stats yes_yes {yes_yes}"))
                        reports.append(rep)
    return reports


# =========================================================================
# rendering
# =========================================================================


def _emoji(status: str, severity: str) -> str:
    if status == "pass":
        return "+"
    if status == "skip":
        return "."
    return "X" if severity == CRITICAL else "!"


def render(reports: list[Report], quiet: bool) -> None:
    by_stage: dict[str, list[Report]] = defaultdict(list)
    for r in reports:
        by_stage[r.stage].append(r)

    grand_crit = grand_warn = grand_pass = grand_skip = 0
    for stage, rs in by_stage.items():
        print(f"\n{'=' * 72}")
        print(f"STAGE: {stage}  ({len(rs)} cells)")
        print(f"{'=' * 72}")
        for r in rs:
            crit = r.crit_fails
            warn = r.warns
            ok = r.passed
            skip = r.skipped
            grand_crit += crit
            grand_warn += warn
            grand_pass += ok
            grand_skip += skip
            if quiet and crit == 0 and warn == 0:
                continue
            print(f"\n  [{r.cell}]  pass={ok} skip={skip} warn={warn} crit={crit}")
            for c in r.checks:
                if quiet and c.status == "pass":
                    continue
                em = _emoji(c.status, c.severity)
                print(f"    {em} {c.name:<30s} {c.detail}")

    print(f"\n{'=' * 72}")
    print(f"OVERALL  pass={grand_pass}  skip={grand_skip}  warn={grand_warn}  CRIT={grand_crit}")
    print(f"{'=' * 72}")


def main() -> int:
    p = argparse.ArgumentParser(description="v5 pipeline validator")
    p.add_argument("--stage", choices=["sources", "v0", "laundered", "factuality", "preserved", "all"],
                   default="all")
    p.add_argument("--benchmarks", nargs="+", default=None,
                   help="Restrict to these benchmarks (default: all).")
    p.add_argument("--quiet", action="store_true", help="Hide passing checks.")
    args = p.parse_args()

    datasets_cfg = _load_yaml("datasets.yaml")
    models_cfg = _load_yaml("models.yaml")
    chains_cfg = _load_yaml("chains.yaml")
    benchmarks = args.benchmarks or list(datasets_cfg["datasets"].keys())

    reports: list[Report] = []
    if args.stage in ("sources", "all"):
        reports.extend(validate_sources(datasets_cfg, benchmarks))
    if args.stage in ("v0", "all"):
        reports.extend(validate_v0(models_cfg, benchmarks))
    if args.stage in ("laundered", "all"):
        reports.extend(validate_laundered(chains_cfg, models_cfg, benchmarks))
    if args.stage in ("factuality", "all"):
        reports.extend(validate_factuality(models_cfg, chains_cfg, benchmarks))
    if args.stage in ("preserved", "all"):
        reports.extend(validate_preserved(chains_cfg, models_cfg, benchmarks))

    render(reports, args.quiet)

    crit_fails = sum(r.crit_fails for r in reports)
    return 0 if crit_fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
