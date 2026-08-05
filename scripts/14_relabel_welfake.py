"""Correct the inverted WELFake labels IN PLACE, without resampling the corpus.

THE DEFECT
----------
`11_fetch_welfake.py::_normalise_label` documents its assumption:

    "Upstream label space: 1=real, 0=fake. Invert to internal 0=real, 1=fake."

The assumption is false. In `data/WelFake/WELFake_Dataset.csv`, upstream **0 is real**:
21,266 of the 21,282 articles containing "(Reuters)" carry upstream label 0, while all
6,081 containing the hyperpartisan boilerplate "Featured image via" carry label 1.

So the class the paper calls human-real is WELFake's hyperpartisan class, and the class it
calls human-fake is its mainstream-publisher class. GossipCop and IFND are unaffected.

WHY NOT SIMPLY RE-RUN `11_fetch_welfake.py` WITH A CORRECTED MAP
----------------------------------------------------------------
Because it would draw a DIFFERENT 2000-item sample. Both `stratified_sample()` and
`train_val_test_split()` in `src/data_utils/sampling.py` create one `random.Random(seed)`
*before* looping `for label in labels`. Flipping the label field changes the order in which
the two piles consume the RNG stream, so the draws change. That would invalidate the human
baseline, Table 8, the style margin -- everything measured on the untouched corpus.

This script therefore relabels the EXISTING records. The article set never moves, so every
number measured on the untouched corpus is preserved exactly (AUROC is invariant when class
names and score direction are exchanged together).

WHAT CHANGES
------------
    label        0 <-> 1
    label_class  "real" <-> "fake"
    id           welfake:real:N <-> welfake:fake:N     (N, the CSV row index, is preserved)

Text, title, word_count and meta.row_index are untouched.

Flipping the id token is deliberate: every downstream artifact keys on these ids, so any
attempt to reuse the old V0 / laundered / preserved / factuality / detector files against the
relabelled corpus will fail loudly instead of silently mixing the two label conventions.
Those artifacts must be regenerated; `--archive-downstream` moves them aside.

Usage
-----
    ../.venv/bin/python scripts/14_relabel_welfake.py                    # dry run + all checks
    ../.venv/bin/python scripts/14_relabel_welfake.py --commit
    ../.venv/bin/python scripts/14_relabel_welfake.py --commit --archive-downstream

After --commit, re-run `88_style_probe.py`: the WELFake baseline style-9 AUROC must be
UNCHANGED. If it moved, the article set moved, and you must restore from the archive.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "data" / "sources" / "welfake"
SPLITS = SRC / "splits"
CSV_PATH = REPO_ROOT / "data" / "WelFake" / "WELFake_Dataset.csv"

FILES = ("articles.jsonl", "splits/train.jsonl", "splits/val.jsonl", "splits/test.jsonl")

# Downstream artifacts keyed on the old ids. All must be regenerated after a relabel.
#
# Explicit paths are brittle: the first version of this list omitted `data/factuality/`,
# `data/preserved/judge_stats/` and the `results/` resume checkpoints, so 50_factuality_check.py
# resumed against 32,591 stale verdicts and began appending new ones into the same files. The
# glob roots below are swept for any directory named `welfake` at any depth instead.
DOWNSTREAM_ROOTS = (
    "data/v0", "data/laundered", "data/preserved", "data/factuality",
    "data/detectors", "data/detectors_adv", "data/detectors_lc",
    "results/eval", "results/eval_symmetric", "results/v0", "results/factuality",
)
# Append-only per-cell logs, named rather than nested.
DOWNSTREAM_LOG_GLOBS = (
    "results/refusals/*welfake*.jsonl",
    "results/v0_grounding_flags/*welfake*.jsonl",
    "results/laundering_grounding_flags/*welfake*.jsonl",
    "results/factuality_sanity_flags/*welfake*.jsonl",
    "results/factuality_parse_failures/*welfake*.jsonl",
    "results/length_anomalies/*welfake*.jsonl",
)

REAL_MARKERS = ("(Reuters)", "WASHINGTON (Reuters)")
FAKE_MARKERS = ("Featured image via", "21st Century Wire", "via Getty Images")


def jl(p: Path) -> list[dict]:
    with p.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def flip(rec: dict) -> dict:
    old = int(rec["label"])
    if old not in (0, 1):
        raise ValueError(f"unexpected label {old!r} on {rec.get('id')}")
    new = 1 - old
    new_class = "real" if new == 0 else "fake"
    rid = str(rec["id"])
    prefix, old_class, n = rid.split(":")
    assert prefix == "welfake", rid
    assert old_class == ("real" if old == 0 else "fake"), f"id/label disagree: {rid} label={old}"
    out = dict(rec)
    out["label"] = new
    out["label_class"] = new_class
    out["id"] = f"welfake:{new_class}:{n}"
    return out


def text_of(r: dict) -> str:
    return f"{r.get('title') or ''} {r.get('text') or r.get('body') or ''}"


def check_registers(records: list[dict], tag: str) -> dict:
    counts = {"real": Counter(), "fake": Counter()}
    n = Counter(r["label_class"] for r in records)
    for r in records:
        t = text_of(r)
        for m in REAL_MARKERS + FAKE_MARKERS:
            if m in t:
                counts[r["label_class"]][m] += 1
    print(f"\n  [{tag}]  real={n['real']}  fake={n['fake']}")
    print(f"    {'marker':<24}{'in real':>10}{'in fake':>10}")
    for m in REAL_MARKERS + FAKE_MARKERS:
        print(f"    {m:<24}{counts['real'][m]:>10}{counts['fake'][m]:>10}")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--commit", action="store_true", help="write the relabelled files in place")
    ap.add_argument("--archive-downstream", action="store_true",
                    help="also move the WELFake artifacts keyed on the old ids out of the way")
    ap.add_argument("--archive-suffix", default="pre_relabel",
                    help="directory suffix for archived originals")
    a = ap.parse_args()

    for rel in FILES:
        if not (SRC / rel).exists():
            sys.exit(f"missing {SRC / rel}")

    original = {rel: jl(SRC / rel) for rel in FILES}
    relabelled = {rel: [flip(r) for r in recs] for rel, recs in original.items()}

    print("=" * 84)
    print("WELFake relabel — dry run" if not a.commit else "WELFake relabel — COMMIT")
    print("=" * 84)

    # ---- invariants ---------------------------------------------------------
    for rel in FILES:
        o, n = original[rel], relabelled[rel]
        assert len(o) == len(n)
        idx_o = Counter(r["meta"]["row_index"] for r in o) if "meta" in o[0] else None
        idx_n = Counter(r["meta"]["row_index"] for r in n) if "meta" in n[0] else None
        if idx_o is not None:
            assert idx_o == idx_n, f"{rel}: row-index multiset changed"
        assert Counter(int(r["label"]) for r in o) == Counter(int(r["label"]) for r in n), \
            f"{rel}: class sizes changed"
        for ro, rn in zip(o, n):
            assert ro["text"] == rn["text"] and ro["title"] == rn["title"], f"{rel}: text mutated"
            assert int(ro["label"]) != int(rn["label"]), f"{rel}: label not flipped"
        print(f"  {rel:<22} n={len(o):<6} class sizes preserved, text untouched, every label flipped")

    # ---- ground truth: the raw CSV -----------------------------------------
    print("\n  Cross-checking the new labels against the raw CSV (upstream 0 == real)...")
    try:
        import pandas as pd
        df = pd.read_csv(CSV_PATH, usecols=["label"])
        upstream = df["label"].to_dict()
        bad = 0
        checked = 0
        for r in relabelled["articles.jsonl"]:
            i = r["meta"]["row_index"]
            if i not in upstream:
                continue
            checked += 1
            expect = 0 if int(upstream[i]) == 0 else 1     # internal 0 = real
            if int(r["label"]) != expect:
                bad += 1
        if bad:
            sys.exit(f"  FAIL: {bad}/{checked} relabelled records disagree with the raw CSV")
        print(f"  OK: all {checked:,} relabelled records agree with upstream (0 = real)")
    except FileNotFoundError:
        print(f"  SKIP: {CSV_PATH} not present; cannot cross-check")

    # ---- register sanity ----------------------------------------------------
    before = check_registers(original["articles.jsonl"], "BEFORE — as published")
    after = check_registers(relabelled["articles.jsonl"], "AFTER — relabelled")

    fake_boiler_after = sum(after["fake"][m] for m in FAKE_MARKERS)
    fake_boiler_real_after = sum(after["real"][m] for m in FAKE_MARKERS)
    if fake_boiler_after <= fake_boiler_real_after:
        sys.exit("  FAIL: hyperpartisan boilerplate is still concentrated in the 'real' class")
    print(f"\n  OK: hyperpartisan boilerplate now sits in the FAKE class "
          f"({fake_boiler_after} vs {fake_boiler_real_after})")

    if not a.commit:
        print("\nDRY RUN — nothing written. Re-run with --commit (and --archive-downstream).")
        return 0

    # ---- commit -------------------------------------------------------------
    archive = SRC.parent / f"welfake_{a.archive_suffix}"
    if archive.exists():
        sys.exit(f"archive already exists: {archive} — refusing to overwrite")
    shutil.copytree(SRC, archive)
    print(f"\n  archived originals -> {archive}")

    for rel in FILES:
        path = SRC / rel
        with path.open("w") as f:
            for r in relabelled[rel]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  wrote {path.relative_to(REPO_ROOT)}")

    man = SRC / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        m["relabelled"] = {
            "reason": "11_fetch_welfake.py::_normalise_label inverted the upstream convention; "
                      "upstream 0 is real. Relabelled in place; the article set is unchanged.",
            "script": "scripts/14_relabel_welfake.py",
            "archive": str(archive.relative_to(REPO_ROOT)),
        }
        man.write_text(json.dumps(m, indent=2))
        print(f"  updated {man.relative_to(REPO_ROOT)}")

    if a.archive_downstream:
        print("\n  archiving downstream artifacts keyed on the old ids:")
        moved = 0
        targets: list[Path] = []
        for root in DOWNSTREAM_ROOTS:
            base = REPO_ROOT / root
            if not base.exists():
                continue
            if base.name == "welfake":
                targets.append(base)
            targets.extend(p for p in base.rglob("welfake") if p.is_dir())
        for p in sorted(set(targets), key=lambda x: len(x.parts), reverse=True):
            if not p.exists():
                continue
            dest = p.with_name(p.name + f"_{a.archive_suffix}")
            if dest.exists():
                print(f"    skip (archive exists): {p.relative_to(REPO_ROOT)}")
                continue
            shutil.move(str(p), str(dest))
            print(f"    {p.relative_to(REPO_ROOT)}")
            moved += 1

        logs = REPO_ROOT / "results" / f"_{a.archive_suffix}_logs"
        n_logs = 0
        for pattern in DOWNSTREAM_LOG_GLOBS:
            for f in REPO_ROOT.glob(pattern):
                logs.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(logs / f.name))
                n_logs += 1
        print(f"  moved {moved} directories and {n_logs} append-only logs")
    else:
        print("\n  ** Downstream artifacts NOT archived. **")
        print("  V0, laundered, preserved, factuality, detectors and results/eval* for WELFake are")
        print("  keyed on the old ids and MUST be regenerated. Re-run with --archive-downstream,")
        print("  or move them aside by hand, before regenerating.")

    print("\nNEXT")
    print("  1. ../.venv/bin/python scripts/88_style_probe.py --skip-baseline-full")
    print("     -> the WELFake baseline style-9 AUROC must be UNCHANGED (AUROC is invariant).")
    print("  2. Regenerate: 30_generate_v0.py, 31_generate_ar.py, 40_launder.py, 50_factuality_check.py")
    print("  3. Retrain:    60_train_detectors.py --benchmarks welfake")
    return 0


if __name__ == "__main__":
    sys.exit(main())
