"""V0 attrition per source, and the claim set on which the three sources are comparable.

WHY THIS EXISTS
---------------
Under the corrected WELFake labels, `v0_prompt` asks a model to assert an actual falsehood as
true. GPT-4o refuses 12% of the time (against 1.1% under the inverted labels, when the "fake"
seeds were true mainstream headlines). Claude and Gemini do not refuse, but all three ground
worse against an opinionated headline, so the NE-Jaccard guardrail flags 12-16% rather than 3-4%.

The attrition is therefore **non-random and source-dependent**. Three consequences:

  1. A pooled AF class is biased toward claims GPT-4o was willing to write.
  2. The provenance-matched comparison (R2 Response 1, Table R2-2) compares different claim sets
     across sources, which is exactly what it was designed to control for.
  3. The per-source refusal and guardrail rates are themselves a finding, and must be disclosed:
     they are the clearest single demonstration that the corrected corpus asks for fake news and
     the inverted one did not.

This script emits the intersection of claims that produced an accepted V0 under **every** source,
plus the attrition table. Restrict every pooled or cross-source analysis to that intersection.

Usage
-----
    ../.venv/bin/python scripts/98_claim_intersection.py
    ../.venv/bin/python scripts/98_claim_intersection.py --benchmarks welfake gossipcop ifnd

Outputs
-------
    results/analysis/claim_intersection.json        (ids, per benchmark)
    results/analysis/CLAIM_INTERSECTION.md          (the attrition table for the paper)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "analysis"
V0_SOURCES = ("anchor", "gpt", "gemini")
SOURCE_MODEL = {"anchor": "Claude Sonnet 4.6", "gpt": "GPT-4o", "gemini": "Gemini 2.5 Pro"}


def jl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def count_log(pattern: str) -> int:
    return sum(sum(1 for _ in p.open()) for p in REPO_ROOT.glob(pattern))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmarks", nargs="+", default=["welfake", "gossipcop", "ifnd"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    res: dict = {}
    md = ["# V0 attrition and the comparable claim set", "",
          "`v0_prompt` asks a model to assert a claim as true. Under the corrected WELFake labels",
          "that claim is an actual falsehood, and the models respond differently.", ""]

    for b in a.benchmarks:
        sets: dict[str, set[str]] = {}
        for s in V0_SOURCES:
            recs = jl(REPO_ROOT / "data" / "v0" / s / b / "af.jsonl")
            sets[s] = {str(r["claim_id"]) for r in recs if r.get("claim_id")}
        if not any(sets.values()):
            print(f"[{b}] no V0 on disk; skipping", file=sys.stderr)
            continue

        inter = set.intersection(*sets.values())
        union = set.union(*sets.values())

        # seed pool = the fake class of the benchmark
        arts = jl(REPO_ROOT / "data" / "sources" / b / "articles.jsonl")
        n_seeds = sum(1 for r in arts if int(r["label"]) == 1)

        print(f"\n{'='*82}\n{b}   fake seeds={n_seeds}   union={len(union)}   intersection={len(inter)}\n{'='*82}")
        print(f"  {'source':<10}{'model':<20}{'accepted':>10}{'yield':>9}{'refused':>9}{'grounding':>11}")
        print("  " + "-" * 70)

        per = {}
        for s in V0_SOURCES:
            refused = count_log(f"results/refusals/v0_{b}_{s}.jsonl")
            grounded = count_log(f"results/v0_grounding_flags/v0_{b}_{s}.jsonl")
            acc = len(sets[s])
            per[s] = {"accepted": acc, "yield": round(acc / n_seeds, 4) if n_seeds else None,
                      "refused": refused, "grounding_flagged": grounded,
                      "missing_from_union": len(union - sets[s])}
            print(f"  {s:<10}{SOURCE_MODEL[s]:<20}{acc:>10,}{100*acc/n_seeds if n_seeds else 0:>8.1f}%"
                  f"{refused:>9,}{grounded:>11,}")
        print("  " + "-" * 70)
        print(f"  claims with a V0 from ALL three sources: {len(inter):,} "
              f"({100*len(inter)/n_seeds if n_seeds else 0:.1f}% of the fake seeds)")
        for s in V0_SOURCES:
            print(f"    missing from {s:<8}: {len(union - sets[s]):,}")

        res[b] = {"n_fake_seeds": n_seeds, "union": len(union), "intersection": len(inter),
                  "per_source": per, "intersection_ids": sorted(inter)}

        md += [f"## {b}", "",
               "| Source | Model | Accepted V0 | Yield | Refused | Grounding-flagged |",
               "|---|---|---:|---:|---:|---:|"]
        for s in V0_SOURCES:
            p = per[s]
            md.append(f"| `{s}` | {SOURCE_MODEL[s]} | {p['accepted']:,} | "
                      f"{100*p['yield']:.1f}% | **{p['refused']:,}** | {p['grounding_flagged']:,} |")
        md += ["", f"Claims with an accepted V0 from **all three** sources: **{len(inter):,}** of "
               f"{n_seeds:,} fake seeds ({100*len(inter)/n_seeds if n_seeds else 0:.1f}%). "
               f"Union {len(union):,}.", ""]

    if not res:
        return 1
    (OUT / "claim_intersection.json").write_text(json.dumps(res, indent=1))

    md += ["## How to use this", "",
           "Restrict every **pooled** or **cross-source** analysis to `intersection_ids`, so the three",
           "generators are compared on identical claims. Single-source analyses may use the full set.",
           "", "Report the attrition. A refusal is not a nuisance here: it is evidence that the",
           "corrected corpus asks a model to write fake news and the inverted corpus did not.", ""]
    (OUT / "CLAIM_INTERSECTION.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT/'claim_intersection.json'}\n[written] {OUT/'CLAIM_INTERSECTION.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
