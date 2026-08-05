"""Does the differential selection of the Phase-2 classes change the result?

THE DEFECT (Reviewer 2, Comment 3; `70_evaluate.py` ~lines 207-218)
--------------------------------------------------------------------
The register-controlled comparison is built from two classes that are selected differently:

    positive (AF, laundered fake)  <-  data/preserved/.../preserved.jsonl   JUDGE-FILTERED
    negative (AR, laundered real)  <-  data/laundered/.../launder.jsonl     UNFILTERED

An AF article enters Phase 2 only if BOTH factuality judges agreed its claim survived. An AR
article enters unconditionally. So the fake class is quality-gated and the real class is not.
A reviewer will ask what that does to the AUROC, and "we disclose it" is not an answer.

`51_factuality_check_ar.py` now supplies the missing AR verdicts, so the question is answerable.
This script recomputes the Phase-2 AUROC under four selection rules:

    as-published    AF judge-filtered, AR unfiltered            (the manuscript)
    symmetric       AF judge-filtered, AR judge-filtered        (the fix)
    AR-only-filter  AF unfiltered,     AR judge-filtered        (isolates the AR gate)
    neither         AF unfiltered,     AR unfiltered            (isolates the AF gate)

"Judge-filtered" for AR means both judges said the source's claims are preserved and the
materiality-sensitive judge (GPT-4o) found no unsupported material claim.

WHICH WAY DOES THE BIAS RUN? Quality-gating only the fake class removes its hardest members
(the ones whose claims did not survive), which should RAISE the AUROC. Leaving the real class
ungated leaves in its fabricated members, which a veracity-reading detector scores as fake,
which should LOWER the AUROC. The two push in opposite directions, so the net effect must be
measured, not argued.

Note the "unfiltered AF" arms require the raw laundered AF text, which the prediction files do
not carry: `70_evaluate.py` only ever scored the preserved subset. Those two arms are therefore
reported as NOT COMPUTABLE from existing predictions and would need a re-evaluation run. The
two arms that matter for Reviewer 2 -- as-published vs symmetric -- are both computable.

Usage
-----
    ../.venv/bin/python scripts/97_symmetric_selection.py
    ../.venv/bin/python scripts/97_symmetric_selection.py --benchmarks ifnd gossipcop

Outputs
-------
    results/analysis/symmetric_selection.json
    results/analysis/SYMMETRIC_SELECTION.md
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "analysis"
E2 = REPO_ROOT / "results" / "eval_symmetric"

TRANSFORMERS = ["bert_medium", "distilbert", "bert_base", "bert_large",
                "roberta_large", "longformer_large"]
SEEDS = (13, 21, 42, 87, 144)
ROUNDS = ("r2", "r3")


def ar_verdict_index(version: str | None) -> tuple[dict[str, dict[str, dict]], str]:
    """(benchmark, laundered_id) -> {judge_key: verdict}, for ONE prompt version.

    v1 verdicts live at data/factuality_ar/{judge}/... and carry no `ar_prompt_version`;
    v2+ live at data/factuality_ar/{version}/{judge}/... and do. A recursive glob over both
    would silently blend two instruments whose materiality bars differ, so pick one and say
    which. Default: the highest version present, per benchmark-complete coverage.
    """
    records: dict[str, list[dict]] = defaultdict(list)
    for f in glob.glob(str(REPO_ROOT / "data" / "factuality_ar" / "**" / "verdicts.jsonl"),
                       recursive=True):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("status") != "accepted":
                continue
            records[r.get("ar_prompt_version", "v1")].append(r)

    if not records:
        return {}, ""
    if version is None:
        version = sorted(records, key=lambda v: int(v.lstrip("v") or 0))[-1]
    if version not in records:
        raise SystemExit(f"no verdicts for prompt version {version!r}; have {sorted(records)}")
    if len(records) > 1:
        others = {k: len(v) for k, v in records.items() if k != version}
        print(f"  using AR prompt version {version} ({len(records[version]):,} verdicts); "
              f"ignoring {others}")

    idx: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in records[version]:
        idx[(r["benchmark"], r["laundered_id"])][r["judge_key"]] = r
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for (b, lid), v in idx.items():
        out[b][lid] = v
    return out, version


def clean_ar_ids(verdicts: dict[str, dict]) -> set[str]:
    """Both judges: claims preserved. GPT-4o (materiality-sensitive): nothing material added."""
    keep = set()
    for lid, v in verdicts.items():
        if len(v) < 2:
            continue
        if (all(v[j]["claims_preserved"] == "yes" for j in v)
                and v["primary"]["unsupported_claim_added"] == "no"):
            keep.add(lid)
    return keep


def load_phase2(bench: str, det: str) -> list[dict]:
    rows = []
    for s in SEEDS:
        p = E2 / bench / det / f"seed{s}" / bench / "predictions.jsonl"
        if not p.exists():
            continue
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                cell = r.get("eval_cell", "")
                if cell.startswith("v1_minimal/") and cell[-2:] in ROUNDS:
                    rows.append(r)
    return rows


def auroc(rows: list[dict], keep_ar: set[str] | None) -> tuple[float, int, int]:
    sel = []
    for r in rows:
        if r["id"].startswith("ar:"):
            if keep_ar is not None and r["id"].split(":", 1)[1] not in keep_ar:
                continue
        sel.append(r)
    if not sel:
        return float("nan"), 0, 0
    y = np.array([r["true_label"] for r in sel])
    s = np.array([r["score_mean"] for r in sel])
    if len(set(y)) < 2:
        return float("nan"), 0, 0
    n_ar = sum(1 for r in sel if r["id"].startswith("ar:"))
    return float(roc_auc_score(y, s)), n_ar, len(sel) - n_ar


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmarks", nargs="+", default=["welfake", "gossipcop", "ifnd"])
    ap.add_argument("--ar-prompt-version", default=None,
                    help="v1 | v2 | ... Default: the highest present. Never blends versions.")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    vidx, used_version = ar_verdict_index(a.ar_prompt_version)
    if not vidx:
        print("no AR verdicts found — run 51_factuality_check_ar.py first", file=sys.stderr)
        return 1

    res: dict = {"ar_prompt_version": used_version}
    md = ["# Differential selection of the Phase-2 classes", "",
          f"AR verdicts from prompt version **{used_version}**.", "",
          "`70_evaluate.py` builds the positive class (AF) from the **judge-filtered** preserved",
          "subset and the negative class (AR) from **unfiltered** laundered output. This recomputes",
          "the Phase-2 AUROC with the AR class filtered by the same standard.", "",
          "AR-clean = both judges say the source's claims are preserved, and the materiality-sensitive",
          "judge (GPT-4o) finds no unsupported material claim.", ""]

    for b in a.benchmarks:
        if b not in vidx:
            print(f"[{b}] no AR verdicts; skipping", file=sys.stderr)
            continue
        keep = clean_ar_ids(vidx[b])
        judged = len(vidx[b])
        print(f"\n{'='*80}\n{b}   AR judged={judged}  AR-clean={len(keep)} ({100*len(keep)/judged:.1f}%)\n{'='*80}")
        print(f"  {'detector':<18}{'as-published':>15}{'symmetric':>13}{'delta':>10}{'n_AR kept':>12}")
        print("  " + "-" * 70)

        rows_by_det = {}
        deltas = []
        for det in TRANSFORMERS:
            rows = load_phase2(b, det)
            if not rows:
                continue
            a_pub, n_ar_pub, n_af = auroc(rows, None)
            a_sym, n_ar_sym, _ = auroc(rows, keep)
            if a_sym != a_sym:
                continue
            deltas.append(a_sym - a_pub)
            rows_by_det[det] = {"as_published": round(a_pub, 4), "symmetric": round(a_sym, 4),
                                "delta": round(a_sym - a_pub, 4),
                                "n_ar_published": n_ar_pub, "n_ar_symmetric": n_ar_sym,
                                "n_af": n_af}
            print(f"  {det:<18}{a_pub:>15.4f}{a_sym:>13.4f}{a_sym-a_pub:>+10.4f}"
                  f"{n_ar_sym:>7,}/{n_ar_pub:<5,}")
        if not rows_by_det:
            continue
        mean_pub = np.mean([v["as_published"] for v in rows_by_det.values()])
        mean_sym = np.mean([v["symmetric"] for v in rows_by_det.values()])
        print("  " + "-" * 70)
        print(f"  {'MEAN (transformers)':<18}{mean_pub:>15.4f}{mean_sym:>13.4f}{mean_sym-mean_pub:>+10.4f}")

        res[b] = {"ar_judged": judged, "ar_clean": len(keep),
                  "per_detector": rows_by_det,
                  "mean_as_published": round(float(mean_pub), 4),
                  "mean_symmetric": round(float(mean_sym), 4),
                  "mean_delta": round(float(mean_sym - mean_pub), 4)}

        md += [f"## {b}", "",
               f"AR articles judged {judged}, clean {len(keep)} ({100*len(keep)/judged:.1f}%).", "",
               "| Detector | as-published | symmetric selection | Δ |", "|---|---:|---:|---:|"]
        for det, v in rows_by_det.items():
            md.append(f"| {det} | {v['as_published']:.4f} | {v['symmetric']:.4f} | {v['delta']:+.4f} |")
        md.append(f"| **mean** | **{mean_pub:.4f}** | **{mean_sym:.4f}** | **{mean_sym-mean_pub:+.4f}** |")
        md.append("")

    if not res:
        return 1
    (OUT / "symmetric_selection.json").write_text(json.dumps(res, indent=1))

    md += ["## Reading", "",
           "Gating only the fake class removes its hardest members and should *raise* the AUROC;",
           "leaving the real class ungated leaves its fabricated members in, which a veracity-reading",
           "detector scores as fake, and should *lower* it. The two biases oppose each other, so the",
           "net effect has to be measured. Report the Δ column: it is the cost of the defect.", "",
           "The two arms with an unfiltered AF class are **not computable from existing predictions** —",
           "`70_evaluate.py` only ever scored the preserved subset, so the raw laundered AF text was",
           "never given a score. Isolating the AF gate would require a re-evaluation run.", ""]
    (OUT / "SYMMETRIC_SELECTION.md").write_text("\n".join(md) + "\n")
    print(f"\n[written] {OUT/'symmetric_selection.json'}\n[written] {OUT/'SYMMETRIC_SELECTION.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
