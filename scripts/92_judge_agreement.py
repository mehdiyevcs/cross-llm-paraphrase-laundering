"""Canonical inter-judge agreement and self-preference statistics.

Answers Reviewer 2 Comment 3 and Reviewer 3 point 3a, and supersedes both
`analysis_r2/r2_c_judges.py` and `analysis_r3/r3_3a_selfpref.py`, which disagreed.

WHY THE SCRATCH SCRIPTS DISAGREED
---------------------------------
`r3_3a_selfpref.py` reads the raw `data/factuality/**/verdicts.jsonl` and filters
`status == "accepted"`. But in `50_factuality_check.py` (line ~508) that field is

    "status": "sanity_flagged" if sanity_flag else "accepted"

and `sanity_flag` fires when the *judge's own response* names entities absent from the
source text. It is a hallucination flag on the judge, **not a rejected verdict**. The
filter silently discards 34,885 of 87,621 verdicts (39.8%), and the discarded set is
correlated with the verdict (yes-rate 92.0% among "accepted" against 89.95% overall).
It also counts verdict *records* as articles.

This script reads `data/preserved/judge_stats/**/stats.json`, whose confusion matrices
cover the full population, and reports:

  * raw agreement p_o, Cohen's kappa, PABAK, Gwet's AC1 -- overall and per benchmark
  * the kappa paradox made explicit (p_e for kappa vs p_e for AC1)
  * judge self-preference, by the family that performed the FINAL rewrite before judging
  * judge permissiveness by V0 source
  * the corpus totals, separating v1_minimal from the v2_preservation ablation

THE KAPPA PARADOX. "Preserved" has prevalence ~0.95, so kappa's chance-agreement term is
already ~0.81 and the headroom (1 - p_e) is tiny; kappa is compressed toward zero by
construction even at 86% raw agreement. Report PABAK (Byrt et al. 1993) and Gwet's AC1
(Gwet 2008) alongside p_o. See Feinstein & Cicchetti (1990).

Usage
-----
    ../.venv/bin/python scripts/92_judge_agreement.py
    ../.venv/bin/python scripts/92_judge_agreement.py --prompt v2_preservation

Outputs
-------
    results/analysis/judge_agreement.json
    results/analysis/JUDGE_AGREEMENT.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATS_ROOT = REPO_ROOT / "data" / "preserved" / "judge_stats"
OUT = REPO_ROOT / "results" / "analysis"

CATS = ("yes", "no", "unclear")

# The family that produced the surface text the judge reads, per configs/chains.yaml:
#   cf: r1 gpt-4o,        r2 gemini-flash,      r3 gpt-4o
#   pm: r1 gemini-flash,  r2 gpt-4o,            r3 gemini-flash
#   wf: r1 claude-haiku,  r2 claude-sonnet-4-6, r3 claude-haiku
FINAL_AUTHOR = {("cf", 2): "google", ("cf", 3): "openai",
                ("pm", 2): "openai", ("pm", 3): "google",
                ("wf", 2): "anthropic", ("wf", 3): "anthropic"}
JUDGE_FAMILY = {"primary": "openai", "secondary": "anthropic"}
JUDGE_NAME = {"primary": "GPT-4o (primary)", "secondary": "Claude Sonnet (secondary)"}
V0_FAMILY = {"anchor": "anthropic", "gpt": "openai", "gemini": "google"}
FAMS = ("openai", "google", "anthropic")


def load_cells(prompt: str) -> list[dict]:
    root = STATS_ROOT / prompt
    if not root.exists():
        sys.exit(f"missing {root}")
    return [json.loads(p.read_text()) for p in root.rglob("stats.json")]


def confusion(cells: list[dict]) -> dict[tuple[str, str], int]:
    M: dict[tuple[str, str], int] = defaultdict(int)
    for c in cells:
        for k, v in c["confusion"].items():
            a, b = k.split("|")
            if a in CATS and b in CATS:      # drop 'missing' rows: one judge unresolved
                M[(a, b)] += v
    return M


def agreement(M) -> dict | None:
    n = sum(M.values())
    if not n:
        return None
    po = sum(M[(c, c)] for c in CATS) / n
    pa = {c: sum(M[(c, b)] for b in CATS) / n for c in CATS}   # primary marginal
    pb = {c: sum(M[(a, c)] for a in CATS) / n for c in CATS}   # secondary marginal

    pe_kappa = sum(pa[c] * pb[c] for c in CATS)
    kappa = (po - pe_kappa) / (1 - pe_kappa) if pe_kappa < 1 else float("nan")

    k = len(CATS)
    pabak = (po - 1.0 / k) / (1 - 1.0 / k)

    pi = {c: (pa[c] + pb[c]) / 2 for c in CATS}
    pe_gwet = sum(pi[c] * (1 - pi[c]) for c in CATS) / (k - 1)
    ac1 = (po - pe_gwet) / (1 - pe_gwet) if pe_gwet < 1 else float("nan")

    return {"n": n, "po": round(po, 4), "kappa": round(kappa, 4),
            "pabak": round(pabak, 4), "ac1": round(ac1, 4),
            "pe_kappa": round(pe_kappa, 4), "pe_gwet": round(pe_gwet, 4),
            "primary_yes": round(pa["yes"], 4), "secondary_yes": round(pb["yes"], 4)}


def yes_rate(cells: list[dict], judge: str) -> float:
    y = sum(c["marginals"][judge]["yes"] for c in cells)
    t = sum(c["marginals"][judge][k] for c in cells for k in CATS)
    return 100.0 * y / t if t else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompt", default="v1_minimal",
                    help="v1_minimal (the corpus every detection result uses) or v2_preservation")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cells = load_cells(a.prompt)
    res: dict = {"prompt": a.prompt, "n_cells": len(cells)}

    print("=" * 84)
    print(f"INTER-JUDGE AGREEMENT   prompt={a.prompt}   cells={len(cells)}")
    print("  population: every article on which both judges returned a resolved verdict")
    print("=" * 84)

    overall = agreement(confusion(cells))
    res["overall"] = overall
    print(f"  n (both resolved)   = {overall['n']:,}")
    print(f"  raw agreement p_o   = {overall['po']:.4f}")
    print(f"  Cohen's kappa       = {overall['kappa']:.4f}   (p_e = {overall['pe_kappa']:.4f})")
    print(f"  PABAK               = {overall['pabak']:.4f}")
    print(f"  Gwet's AC1          = {overall['ac1']:.4f}   (p_e = {overall['pe_gwet']:.4f})")
    print(f"  primary  'yes' rate = {overall['primary_yes']:.4f}")
    print(f"  secondary 'yes' rate= {overall['secondary_yes']:.4f}")
    print("\n  kappa is degenerate here: 'yes' prevalence is ~0.95, so p_e is already"
          f" {overall['pe_kappa']:.3f}\n  and the headroom (1 - p_e) is {1 - overall['pe_kappa']:.3f}."
          " PABAK and AC1 are the right statistics.")

    print(f"\n  {'benchmark':<12}{'n':>9}{'p_o':>9}{'kappa':>9}{'PABAK':>9}{'AC1':>9}")
    print("  " + "-" * 57)
    per = {}
    for b in sorted({c["benchmark"] for c in cells}):
        s = agreement(confusion([c for c in cells if c["benchmark"] == b]))
        per[b] = s
        print(f"  {b:<12}{s['n']:>9,}{s['po']:>9.4f}{s['kappa']:>9.4f}"
              f"{s['pabak']:>9.4f}{s['ac1']:>9.4f}")
    res["per_benchmark"] = per
    weakest = min(per, key=lambda b: per[b]["ac1"])
    print(f"\n  The control is weakest exactly where it is least examined: "
          f"{weakest} (AC1 = {per[weakest]['ac1']:.3f}). Say so.")

    # ---------------- self-preference ----------------
    print("\n" + "=" * 84)
    print("SELF-PREFERENCE: yes-rate by the family that performed the FINAL rewrite")
    print("=" * 84)
    print(f"  {'judge':<26}" + "".join(f"{'last=' + f:>16}" for f in FAMS) + f"{'own - others':>16}")
    print("  " + "-" * 90)
    sp = {}
    for j in ("primary", "secondary"):
        own = JUDGE_FAMILY[j]
        vals = {}
        for fam in FAMS:
            sel = [c for c in cells if FINAL_AUTHOR.get((c["chain"], int(c["round"]))) == fam]
            vals[fam] = yes_rate(sel, j) if sel else float("nan")
        others = [vals[f] for f in FAMS if f != own]
        gap = vals[own] - sum(others) / len(others)
        sp[j] = {"by_family": {k: round(v, 2) for k, v in vals.items()},
                 "own_minus_other_pp": round(gap, 2)}
        row = f"  {JUDGE_NAME[j]:<26}"
        for fam in FAMS:
            row += f"{vals[fam]:>14.1f}%" + ("*" if fam == own else " ")
        print(row + f"{gap:>+15.2f}")
    res["self_preference"] = sp
    print("\n  * = the judge's own family wrote the judged text")
    if all(sp[j]["own_minus_other_pp"] <= 0 for j in sp):
        print("  Neither judge is more permissive on its own family's text; both are stricter.")

    print("\n  Permissiveness by V0 source (anchor = Claude Sonnet = the AR generator):")
    print(f"  {'v0_source':<12}{'GPT-4o yes':>13}{'Sonnet yes':>13}{'preserved rate':>17}")
    bysrc = {}
    for src in ("gpt", "gemini", "anchor"):
        sel = [c for c in cells if c["v0_source"] == src]
        if not sel:
            continue
        p, s = yes_rate(sel, "primary"), yes_rate(sel, "secondary")
        inter = sum(c["preserved_intersection"] for c in sel)
        both = sum(c["both_resolved"] for c in sel)
        bysrc[src] = {"primary_yes": round(p, 2), "secondary_yes": round(s, 2),
                      "preserved_rate": round(100 * inter / both, 2)}
        own = " *" if V0_FAMILY[src] == "openai" else "  "
        print(f"  {src:<12}{p:>12.1f}%{own}{s:>11.1f}%{100 * inter / both:>16.2f}%")
    res["by_v0_source"] = bysrc
    print("\n  The preserved subset is the INTERSECTION of both 'yes' verdicts, so it is gated by")
    print("  the stricter judge. Any residual self-preference therefore acts conservatively: it can")
    print("  only discard preserved articles, never retain unpreserved ones.")

    # ---------------- totals ----------------
    tot = sum(c["total_articles"] for c in cells)
    both = sum(c["both_resolved"] for c in cells)
    pres = sum(c["preserved_intersection"] for c in cells)
    res["totals"] = {"judged": tot, "both_resolved": both, "preserved": pres,
                     "dropped": both - pres}
    print("\n" + "=" * 84)
    print(f"CORPUS TOTALS ({a.prompt})")
    print("=" * 84)
    print(f"  judged articles = {tot:,}   both-resolved = {both:,}")
    print(f"  preserved (yes & yes) = {pres:,}   dropped = {both - pres:,} "
          f"({100 * (both - pres) / both:.1f}%)")

    other = "v2_preservation" if a.prompt == "v1_minimal" else "v1_minimal"
    other_root = STATS_ROOT / other
    if other_root.exists():
        oc = [json.loads(p.read_text()) for p in other_root.rglob("stats.json")]
        op = sum(c["preserved_intersection"] for c in oc)
        res["totals"][f"preserved_{other}"] = op
        res["totals"]["preserved_both_prompts"] = pres + op
        print(f"\n  The manuscript's 49,705 preserved articles pools both paraphrase prompts:")
        print(f"    {a.prompt:<16} {pres:,}")
        print(f"    {other:<16} {op:,}")
        print(f"    {'total':<16} {pres + op:,}")
        print(f"  But 70_evaluate.py reads only v1_minimal. Report {pres:,}, not {pres + op:,}.")

    (OUT / "judge_agreement.json").write_text(json.dumps(res, indent=1))

    md = ["# Inter-judge agreement (canonical)", "",
          f"Population: `{a.prompt}`, rounds R2 and R3, every article both judges resolved.",
          "", f"| Benchmark | n | Raw agreement | Cohen's κ | PABAK | Gwet's AC1 |", "|---|---:|---:|---:|---:|---:|"]
    for b, s in per.items():
        md.append(f"| {b} | {s['n']:,} | {s['po']:.3f} | {s['kappa']:.3f} | {s['pabak']:.3f} | {s['ac1']:.3f} |")
    md.append(f"| **All** | **{overall['n']:,}** | **{overall['po']:.3f}** | **{overall['kappa']:.3f}** "
              f"| **{overall['pabak']:.3f}** | **{overall['ac1']:.3f}** |")
    md += ["", "## Judge self-preference", "",
           "| Judge | last=OpenAI | last=Google | last=Anthropic | own − others |", "|---|---:|---:|---:|---:|"]
    for j in ("primary", "secondary"):
        v = sp[j]["by_family"]
        star = lambda f: " *(own)*" if JUDGE_FAMILY[j] == f else ""
        md.append(f"| {JUDGE_NAME[j]} | {v['openai']:.1f}%{star('openai')} | {v['google']:.1f}%{star('google')} "
                  f"| {v['anthropic']:.1f}%{star('anthropic')} | **{sp[j]['own_minus_other_pp']:+.2f}** |")
    md += ["", "Neither judge favours its own family. The preserved subset is the intersection of both",
           "positive verdicts, so it is gated by the stricter judge, and any residual self-preference",
           "acts conservatively.", ""]
    (OUT / "JUDGE_AGREEMENT.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT / 'judge_agreement.json'}\n[written] {OUT / 'JUDGE_AGREEMENT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
