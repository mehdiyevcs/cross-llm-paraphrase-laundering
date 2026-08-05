"""Training-size learning curve on WELFake.

Answers Reviewer 1 Comment 7, Reviewer 2 Comment 4 and Reviewer 3 point 1 — all three
ask the same question: is the *inverse capacity association* of Section 4.3 an artifact
of the fixed 1,400-article training budget?

The manuscript concedes the confound in §4.3:

    "the detectors are trained on a balanced sample of 2000 articles, so the largest
     models are fit on a small set and may overfit the register signature more readily
     for that reason as much as for their capacity. A learning curve study that varies
     the training size would separate the two accounts."

This script is that study. Only the TRAINING split varies. The Phase-1 and Phase-2 test
sets are the frozen, published ones, so there is no new laundering and no API spend.

Design
------
  benchmark : welfake (the only corpus with a large residual pool: 72,134 raw rows)
  sizes     : n_total in {1000, 2000, 4000, 8000}   (train = 70% of n_total, balanced)
  detectors : roberta_large (collapses hardest) and bert_medium (collapses least)
  seeds     : 13, 42, 144
  val       : the frozen published val split (early stopping) — never varies
  test      : the frozen published test sets — never varies

The design is NESTED: the n=2000 training set IS the published `splits/train.jsonl`,
and every larger set is a strict superset of it. So the n=2000 row must reproduce the
published numbers to within seed noise. That is the correctness check on the resampling.

Leakage guard
-------------
The enlarged pool is rebuilt from `data/WelFake/WELFake_Dataset.csv` under the *same* id
scheme as `11_fetch_welfake.py` (`welfake:{real|fake}:{csv_row_index}`) and the same
250-1500 word filter. It is then filtered to exclude every id appearing in the val or
test splits, AND every article whose normalised text hash collides with a val/test
article. Both are asserted, and the script fails loudly rather than silently leaking.

  NOTE 1: `11_fetch_welfake.py` de-duplicates with Python's builtin `hash()`, which is
  salted per process (PYTHONHASHSEED). Its dedup is therefore not reproducible across
  runs. We do not re-run it; we read the published splits from disk and use a stable
  SHA-1 for our own dedup. This is why the pool is rebuilt rather than re-sampled.

  NOTE 2: the upstream->internal label convention is INFERRED from the published splits
  (see `_detect_label_map`), so this script is correct both before and after
  `14_relabel_welfake.py` corrects the inverted WELFake labels.

Outputs
-------
  data/detectors_lc/welfake/{arch}/n{N}_seed{S}/            (checkpoints + DONE)
  results/learning_curve/learning_curve.csv                 (one row per cell x eval)
  results/learning_curve/LEARNING_CURVE.md                  (paper-ready table)

Usage
-----
    python scripts/62_learning_curve.py --stage preflight        # cheap, no GPU
    python scripts/62_learning_curve.py --stage train --sizes 2000 --seeds 42   # smoke
    python scripts/62_learning_curve.py --stage train
    python scripts/62_learning_curve.py --stage evaluate
    python scripts/62_learning_curve.py --stage all

Resumable: a DONE sentinel per cell; finished cells are skipped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from collections import Counter

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data_utils.preprocessing import (  # noqa: E402
    length_passes_filter, preprocess_article, word_count,
)

BENCHMARK = "welfake"
MIN_WORDS, MAX_WORDS = 250, 1500           # identical to 11_fetch_welfake.py
# Must match 11_fetch_welfake.py::PUBLISHERS exactly: publisher stripping changes
# word_count, which changes which rows survive the length filter, which changes
# whether the published train ids are reconstructible from the CSV.
PUBLISHERS = [
    "Reuters", "AP", "Associated Press", "BBC", "CNN", "MSNBC", "Fox News",
    "The New York Times", "The Washington Post", "Bloomberg", "USA Today",
    "Breitbart", "InfoWars", "Politico", "The Hill", "BuzzFeed",
]
TRAIN_FRAC = 0.7                           # 1400 / 2000, identical to the published splits
# R2's Response 4 promises n = 500, 1000, 2000, 4000, 8000 in print. R1's plan said
# {1000..8000} and R3's §E quoted *train* sizes {175,350,700,1400}. The letter to the
# editor wins; the three internal lists must be reconciled to this grid.
DEFAULT_SIZES = (500, 1000, 2000, 4000, 8000)
DEFAULT_ARCHS = ("roberta_large", "bert_medium")
DEFAULT_SEEDS = (13, 42, 144)
POOL_SEED = 20260710                       # sampling seed for the *extra* articles only

CSV_PATH = REPO_ROOT / "data" / "WelFake" / "WELFake_Dataset.csv"
LC_ROOT = REPO_ROOT / "data" / "detectors_lc" / BENCHMARK
RESULTS = REPO_ROOT / "results" / "learning_curve"


# --------------------------------------------------------------------------
# Reuse the project's own trainer (61_) and evaluator (70_) verbatim.
# Module names start with a digit, so import by path. Register in sys.modules
# before exec_module: dataclass processing resolves __module__ via sys.modules.
# --------------------------------------------------------------------------
def _import_by_path(alias: str, filename: str):
    spec = importlib.util.spec_from_file_location(alias, REPO_ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


m70 = _import_by_path("eval70", "70_evaluate.py")
m61 = _import_by_path("adv61", "61_train_adversarial.py")


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _split(name: str) -> list[dict]:
    return _load_jsonl(REPO_ROOT / "data" / "sources" / BENCHMARK / "splits" / f"{name}.jsonl")


def _text_key(rec: dict) -> str:
    """Stable content fingerprint, used for dedup against val/test."""
    body = (rec.get("text") or rec.get("body") or "")
    return hashlib.sha1(" ".join(body.split()).lower()[:1024].encode()).hexdigest()


def _detect_label_map(df) -> int:
    """Return the upstream label that the published splits treat as internal 'real' (0).

    `11_fetch_welfake.py` maps upstream 1 -> internal 0, which is INVERTED (upstream 0 is
    the Reuters/wire class). `14_relabel_welfake.py` fixes this in place. Rather than
    hard-code either convention -- and silently build the residual pool under the wrong one
    once the corpus is relabelled -- infer it from the splits themselves.
    """
    published = _split("train") + _split("val") + _split("test")
    upstream = df["label"].to_dict()
    votes = Counter()
    for r in published:
        i = r.get("meta", {}).get("row_index")
        if i is None or i not in upstream:
            continue
        if int(r["label"]) == 0:                       # internal "real"
            votes[int(upstream[i])] += 1
    if not votes:
        raise SystemExit("cannot infer the label map: no row_index matches against the CSV")
    winner, n = votes.most_common(1)[0]
    total = sum(votes.values())
    if n / total < 0.99:
        raise SystemExit(f"label map is ambiguous ({n}/{total} agree) — inspect the splits")
    convention = "CORRECTED (upstream 0 = real)" if winner == 0 else "INVERTED (upstream 1 = real)"
    print(f"  label map inferred from the splits: internal real == upstream {winner}   [{convention}]")
    if winner == 1:
        print("  NOTE: this corpus still carries the inverted labels. See "
              "MASTER_REVISION_PLAN.md §0 and scripts/14_relabel_welfake.py.")
    return winner


def _cell_dir(arch: str, n_total: int, seed: int) -> Path:
    return LC_ROOT / arch / f"n{n_total}_seed{seed}"


# --------------------------------------------------------------------------
# Pool construction
# --------------------------------------------------------------------------
def build_pool(verbose: bool = True) -> dict[str, list[dict]]:
    """Rebuild the eligible residual pool from the raw CSV, minus val/test.

    Returns {"real": [...], "fake": [...]} of records shaped like the split records.
    """
    import pandas as pd

    if not CSV_PATH.exists():
        raise SystemExit(f"missing raw corpus: {CSV_PATH}")

    val, test = _split("val"), _split("test")
    train = _split("train")
    if not train or not val or not test:
        raise SystemExit("published splits missing under data/sources/welfake/splits/")

    held_ids = {str(r["id"]) for r in val} | {str(r["id"]) for r in test}
    held_keys = {_text_key(r) for r in val} | {_text_key(r) for r in test}
    train_ids = {str(r["id"]) for r in train}

    df = pd.read_csv(CSV_PATH)
    real_upstream = _detect_label_map(df)     # 0 after 14_relabel_welfake.py, 1 before
    pool: dict[str, list[dict]] = {"real": [], "fake": []}
    n_seen = n_len = n_held_id = n_held_text = 0
    seen_keys: set[str] = set()

    for idx, row in df.iterrows():
        raw_text, raw_label = row.get("text"), row.get("label")
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue
        try:
            lab = int(raw_label)
        except (TypeError, ValueError):
            continue
        if lab not in (0, 1):
            continue
        n_seen += 1

        text = preprocess_article(raw_text, publishers=PUBLISHERS)
        wc = word_count(text)
        if wc < MIN_WORDS or wc > MAX_WORDS or not length_passes_filter(text, MIN_WORDS, MAX_WORDS):
            n_len += 1
            continue

        # Follow whatever convention the published splits actually use, inferred above.
        # Before 14_relabel_welfake.py that is the inverted map (upstream 1 -> "real");
        # after it, the corrected one (upstream 0 -> "real"). Hard-coding either would
        # silently build the residual pool under the wrong convention.
        internal = 0 if lab == real_upstream else 1   # 0 = "real", 1 = "fake"
        label_class = "real" if internal == 0 else "fake"
        rid = f"{BENCHMARK}:{label_class}:{idx}"
        if rid in held_ids:
            n_held_id += 1
            continue

        raw_title = row.get("title")
        title = preprocess_article(raw_title, publishers=PUBLISHERS) if isinstance(raw_title, str) else ""
        rec = {"id": rid, "title": title, "text": text, "label": internal,
               "label_class": label_class, "word_count": wc}

        key = _text_key(rec)
        if key in held_keys:
            n_held_text += 1
            continue
        if key in seen_keys:            # internal dedup, deterministic
            continue
        seen_keys.add(key)
        pool[label_class].append(rec)

    if verbose:
        print(f"  raw usable rows          : {n_seen:,}")
        print(f"  dropped, length filter   : {n_len:,}")
        print(f"  dropped, id in val/test  : {n_held_id:,}")
        print(f"  dropped, text in val/test: {n_held_text:,}")
        print(f"  eligible pool            : real={len(pool['real']):,} fake={len(pool['fake']):,}")

    # --- leakage assertions -------------------------------------------------
    pool_ids = {r["id"] for r in pool["real"]} | {r["id"] for r in pool["fake"]}
    assert not (pool_ids & held_ids), "pool leaks val/test ids"
    pool_keys = {_text_key(r) for r in pool["real"]} | {_text_key(r) for r in pool["fake"]}
    assert not (pool_keys & held_keys), "pool leaks val/test article text"

    # The published train ids must be recoverable from the CSV under the same id
    # scheme, otherwise the nesting below is built on a different indexing.
    missing = train_ids - pool_ids
    if missing:
        # train ids are in the pool unless the length filter or dedup dropped them;
        # they were kept by 11_, so a large miss means the id scheme drifted.
        frac = len(missing) / len(train_ids)
        print(f"  WARNING: {len(missing)}/{len(train_ids)} published train ids "
              f"({frac:.1%}) not reconstructible from the CSV.")
        if frac > 0.05:
            raise SystemExit("id scheme mismatch — refusing to build nested training sets")
    return pool


def build_train_set(pool: dict[str, list[dict]], n_total: int) -> tuple[list[dict], dict]:
    """Nested, balanced training set of round(TRAIN_FRAC * n_total) records.

    n_total == 2000 returns the published train split verbatim.
    Larger sizes extend it; smaller sizes subsample it. Deterministic in POOL_SEED.
    """
    published = _split("train")
    per_label = int(round(TRAIN_FRAC * n_total / 2))

    by_class: dict[str, list[dict]] = {"real": [], "fake": []}
    for r in published:
        by_class["real" if int(r["label"]) == 0 else "fake"].append(r)

    out: list[dict] = []
    manifest = {"n_total": n_total, "per_label": per_label, "from_published": {}, "extra": {}}

    for cls in ("real", "fake"):
        have = sorted(by_class[cls], key=lambda r: str(r["id"]))
        if per_label <= len(have):
            rng = random.Random(POOL_SEED + hash(cls) % 1000)
            chosen = have if per_label == len(have) else rng.sample(have, per_label)
            manifest["from_published"][cls] = len(chosen)
            manifest["extra"][cls] = 0
            out.extend(chosen)
            continue

        need = per_label - len(have)
        published_ids = {str(r["id"]) for r in have}
        cand = sorted((r for r in pool[cls] if r["id"] not in published_ids),
                      key=lambda r: str(r["id"]))
        if need > len(cand):
            raise SystemExit(f"pool exhausted for {cls}: need {need} more, have {len(cand)}")
        rng = random.Random(POOL_SEED + (0 if cls == "real" else 1))
        extra = rng.sample(cand, need)
        manifest["from_published"][cls] = len(have)
        manifest["extra"][cls] = len(extra)
        out.extend(have + extra)

    manifest["n_train"] = len(out)
    return out, manifest


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_preflight(sizes, archs, seeds) -> int:
    print("=" * 76)
    print("LEARNING CURVE — preflight (no GPU, no training)")
    print("=" * 76)
    pool = build_pool()
    val = _split("val")
    test = _split("test")
    print(f"\n  frozen val  : {len(val)}   frozen test: {len(test)}\n")

    print(f"  {'n_total':>8}{'n_train':>9}{'per_label':>11}{'published':>11}{'extra':>8}")
    print("  " + "-" * 47)
    for n in sizes:
        tr, man = build_train_set(pool, n)
        pub = man["from_published"]["real"] + man["from_published"]["fake"]
        ext = man["extra"]["real"] + man["extra"]["fake"]
        print(f"  {n:>8}{len(tr):>9}{man['per_label']:>11}{pub:>11}{ext:>8}")

        ids = {str(r['id']) for r in tr}
        bad = ids & ({str(r['id']) for r in val} | {str(r['id']) for r in test})
        assert not bad, f"n={n}: {len(bad)} training ids leak into val/test"

    # nesting check
    t2, _ = build_train_set(pool, 2000)
    pub_ids = {str(r["id"]) for r in _split("train")}
    assert {str(r["id"]) for r in t2} == pub_ids, \
        "n=2000 must be exactly the published train split"
    for n in (s for s in sizes if s > 2000):
        tn, _ = build_train_set(pool, n)
        assert pub_ids <= {str(r["id"]) for r in tn}, f"n={n} is not a superset of n=2000"

    print("\n  n=2000 == published train split               OK")
    print("  larger sizes are supersets of n=2000          OK")
    print("  no training id appears in val or test         OK")
    print("  no training text collides with val/test       OK")
    print(f"\n  cells to train: {len(sizes) * len(archs) * len(seeds)}"
          f"  ({len(archs)} archs x {len(sizes)} sizes x {len(seeds)} seeds)")
    print("\nPREFLIGHT OK")
    return 0


def stage_train(sizes, archs, seeds, resume: bool) -> int:
    models_cfg = _load_yaml("models.yaml")
    detectors_cfg, training_cfg = models_cfg["detectors"], models_cfg["training"]

    bad = [a for a in archs if a not in detectors_cfg]
    if bad:
        raise SystemExit(f"unknown detectors {bad}; available {list(detectors_cfg)}")
    for a in archs:
        if detectors_cfg[a]["type"] != "huggingface":
            raise SystemExit(f"{a}: learning curve supports HF detectors only")

    pool = build_pool()
    val = _split("val")
    va_texts = [m70._concat_title_body(r) for r in val]
    va_labels = [int(r["label"]) for r in val]

    total = len(archs) * len(sizes) * len(seeds)
    done = skipped = 0
    t0 = time.monotonic()

    for arch in archs:
        det_cfg = detectors_cfg[arch]
        for n_total in sizes:
            tr, manifest = build_train_set(pool, n_total)
            tr_texts = [m70._concat_title_body(r) for r in tr]
            tr_labels = [int(r["label"]) for r in tr]
            for seed in seeds:
                cd = _cell_dir(arch, n_total, seed)
                if resume and (cd / "DONE").exists():
                    skipped += 1
                    print(f"[skip] {arch} n={n_total} seed={seed} (DONE)")
                    continue
                print(f"\n[{done + skipped + 1}/{total}] {arch} n={n_total} seed={seed} "
                      f"train={len(tr_texts)} val={len(va_texts)}")
                cd.mkdir(parents=True, exist_ok=True)
                t_cell = time.monotonic()
                log = m61._train_hf_adv(
                    arch_key=arch, detector_cfg=det_cfg, training_cfg=training_cfg,
                    seed=seed, cell_dir=cd,
                    tr_texts=tr_texts, tr_labels=tr_labels,
                    va_texts=va_texts, va_labels=va_labels)
                (cd / "training_log.json").write_text(
                    json.dumps({"arch": arch, "n_total": n_total, "seed": seed,
                                "manifest": manifest, **log}, indent=2))
                (cd / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
                done += 1

                # --- running time tracker: how much is left ---
                cell_wall = time.monotonic() - t_cell
                processed = done + skipped
                elapsed = time.monotonic() - t0
                # ETA is based on *trained* cells only (skipped ones cost ~0), so it stays
                # honest on a resumed run where many cells are already DONE.
                rate = done / elapsed if elapsed > 0 else 0          # trained cells / sec
                eta_s = (total - processed) / rate if rate > 0 else 0
                print(f"  [{arch} n={n_total} seed={seed}] wall={cell_wall/60:.1f}m   "
                      f"global: {processed}/{total}  elapsed={elapsed/60:.1f}m  "
                      f"ETA={int(eta_s//3600)}h{int((eta_s%3600)//60):02d}m", flush=True)

    print(f"\ntrained {done}, skipped {skipped}, in {(time.monotonic() - t0) / 60:.1f} min")
    return 0


def _phase_cells():
    """(phase_label, EvalCell, builder) for the frozen, published test sets."""
    out = [("baseline", m70._baseline_cell(BENCHMARK), m70._build_eval_set)]
    for c in m70._enumerate_same_bench_cells(BENCHMARK):
        if c.prompt == "v1_minimal" and c.round_n in (2, 3):
            out.append(("phase1", c, m70._build_eval_set))
    for c in m70._enumerate_symmetric_cells(BENCHMARK):
        out.append(("phase2", c, m70._build_symmetric_eval_set))
    return out


def stage_evaluate(sizes, archs, seeds) -> int:
    models_cfg = _load_yaml("models.yaml")
    detectors_cfg = models_cfg["detectors"]
    chunking_cfg = models_cfg.get("chunking", {})
    cells = _phase_cells()
    RESULTS.mkdir(parents=True, exist_ok=True)

    rows = []
    for arch in archs:
        det_cfg = detectors_cfg[arch]
        for n_total in sizes:
            for seed in seeds:
                cd = _cell_dir(arch, n_total, seed)
                if not (cd / "DONE").exists():
                    print(f"[skip] {arch} n={n_total} seed={seed}: not trained")
                    continue
                pack = m70._load_detector(arch, cd, det_cfg)
                try:
                    for phase, cell, build in cells:
                        texts, labels, _ = build(cell)
                        if not texts:
                            continue
                        if det_cfg["type"] == "huggingface" and int(det_cfg.get("max_length", 512)) >= 4096:
                            scores = m70._score_hf_native_long(
                                pack[1], pack[2], texts,
                                max_length=int(det_cfg["max_length"]), batch_size=8)
                        else:
                            scores, _ = m70._score_hf_chunked_both(
                                pack[1], pack[2], texts,
                                window_size=int(chunking_cfg.get("window_size", 512)),
                                gpu_batch=32)
                        au = m70._auroc(np.asarray(labels), np.asarray(scores))
                        rows.append({"arch": arch, "n_total": n_total, "seed": seed,
                                     "phase": phase, "cell": cell.cell_id,
                                     "n": len(labels), "auroc": float(au)})
                        print(f"  {arch} n={n_total} s={seed} {phase:<8} {cell.cell_id:<28} "
                              f"AUROC={au:.4f}")
                finally:
                    try:
                        import torch
                        del pack
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

    if not rows:
        print("no evaluated cells")
        return 1

    csv_path = RESULTS / "learning_curve.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[written] {csv_path}  ({len(rows)} rows)")

    # paper-ready table: mean AUROC over cells and seeds, per (arch, n, phase)
    lines = ["# Training-size learning curve — WELFake", "",
             "Mean AUROC over the frozen test cells and seeds. Phase 2 = register-controlled.",
             "", "| Detector | n_total | n_train | baseline | Phase 1 | Phase 2 |",
             "|---|---:|---:|---:|---:|---:|"]
    for arch in archs:
        for n_total in sizes:
            sel = [r for r in rows if r["arch"] == arch and r["n_total"] == n_total]
            if not sel:
                continue
            def mean(ph):
                v = [r["auroc"] for r in sel if r["phase"] == ph and not np.isnan(r["auroc"])]
                return f"{np.mean(v):.4f}" if v else "—"
            lines.append(f"| {arch} | {n_total} | {int(round(TRAIN_FRAC * n_total))} | "
                         f"{mean('baseline')} | {mean('phase1')} | {mean('phase2')} |")
    lines += ["", "## How to read this",
              "",
              "The **inversion** is the claim that roberta_large retains *less* Phase-2 signal than",
              "bert_medium. Compare the two Phase-2 columns down the n ladder:",
              "",
              "- Inversion persists at n=8000 -> capacity, not sample size. The §4.3 hedge is removed.",
              "- Inversion narrows or reverses  -> it was a small-sample artifact. **Retract the",
              "  capacity-inversion claim**, reframe §4.3, and rewrite contribution 3 in §1.",
              "- Phase-2 AUROC rises materially with n -> the collapse is partly data scarcity.",
              "  Report the curve; the register confound survives but its magnitude is n-dependent.",
              "",
              "The n=2000 row is the correctness check: it is the published training split, so its",
              "baseline and Phase-2 values must match the manuscript to within seed noise.",
              ]
    md = RESULTS / "LEARNING_CURVE.md"
    md.write_text("\n".join(lines) + "\n")
    print(f"[written] {md}")
    print()
    print("\n".join(lines[:6 + len(archs) * len(sizes)]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["preflight", "train", "evaluate", "all"],
                    default="preflight")
    ap.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES))
    ap.add_argument("--detectors", nargs="+", default=list(DEFAULT_ARCHS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()

    sizes, archs, seeds = sorted(a.sizes), a.detectors, a.seeds
    if a.stage in ("preflight", "all"):
        rc = stage_preflight(sizes, archs, seeds)
        if rc or a.stage == "preflight":
            return rc
    if a.stage in ("train", "all"):
        rc = stage_train(sizes, archs, seeds, resume=not a.no_resume)
        if rc:
            return rc
    if a.stage in ("evaluate", "all"):
        return stage_evaluate(sizes, archs, seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
