"""73: complete the missing Longformer Phase-1 evaluation (memory-safe).

Why this exists
---------------
Longformer-large is the only detector whose Phase-1 (standard) evaluation --
untouched human-real (HR) vs laundered fake (AF) -- is missing on WELFake and
GossipCop. The original run OOM'd: Phase 1 scores the FULL-LENGTH HR articles at
4096 tokens with batch_size=8, whereas Phase 2 succeeded because the laundered
texts are shorter and fewer. Without Phase 1, Longformer has no Phase1->Phase2
delta, so 87_statistical_analysis.py drops it and WELFake/GossipCop report only
36 testable cells (6 detectors) instead of 42 (7 detectors).

What this does
--------------
Re-runs ONLY longformer_large, standard mode (HR vs AF), same-benchmark, on
welfake + gossipcop, with batch_size=1 so a single 4096-token forward pass fits
on a T4/A100. It reuses every helper from 70_evaluate.py (data assembly, scoring,
metrics, output format) and only overrides the inference batch size -- so the
resulting AUROCs are numerically consistent with the existing Longformer Phase-2
numbers, just memory-safe. Output goes to the exact paths 87 consumes:

    results/eval/{benchmark}/longformer_large/seed{n}/{benchmark}/predictions.jsonl
    results/eval/{benchmark}/longformer_large/seed{n}/{benchmark}/results.json

After this finishes, re-run:  python scripts/87_statistical_analysis.py
WELFake and GossipCop then become 42 testable cells (Longformer included).

Usage
-----
    python scripts/73_evaluate_longformer_phase1.py
        # welfake+gossipcop, all 5 seeds, baseline + v1_minimal R2/R3, batch 1, fp32

    python scripts/73_evaluate_longformer_phase1.py --dtype bf16
        # bf16 (matches training precision; lower memory for free-tier T4)

    python scripts/73_evaluate_longformer_phase1.py --rounds 1 2 3 --no-baseline
        # also fill R1 (not needed for the significance test)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _load_eval_module():
    """Import 70_evaluate.py as a module (its name starts with a digit).
    Registered in sys.modules BEFORE exec so frozen-dataclass __module__
    resolution works on Python 3.12+/3.14."""
    path = REPO / "scripts" / "70_evaluate.py"
    spec = importlib.util.spec_from_file_location("eval70", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval70"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmarks", nargs="+", default=["welfake", "gossipcop"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42, 87, 144])
    ap.add_argument("--rounds", nargs="+", type=int, default=[2, 3],
                    help="Laundering rounds for v1_minimal cells. R2/R3 are the "
                         "cells the collapse significance test needs.")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Native-long inference batch size. 1 is OOM-safe.")
    ap.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32",
                    help="fp32 matches the existing Phase-2 inference exactly. "
                         "bf16 is safe + lower memory; fp16 only if you must.")
    ap.add_argument("--no-baseline", dest="baseline", action="store_false",
                    default=True, help="Skip the HR-vs-HF baseline cell.")
    ap.add_argument("--no-resume", action="store_true",
                    help="Re-evaluate even if results.json already exists.")
    args = ap.parse_args()

    ev = _load_eval_module()
    import torch

    # --- override the native-long scorer to use a safe batch size -------------
    _orig_native = ev._score_hf_native_long

    def _safe_native(model, tokenizer, texts, max_length, batch_size):  # noqa: ARG001
        return _orig_native(model, tokenizer, texts,
                            max_length=max_length, batch_size=args.batch_size)

    ev._score_hf_native_long = _safe_native

    models_cfg = ev._load_yaml("models.yaml")
    det_cfg = models_cfg["detectors"]["longformer_large"]
    chunk_cfg = models_cfg["chunking"]
    device = ev._select_device()

    def cells_for(bench: str):
        cells = []
        if args.baseline:
            cells.append(ev._baseline_cell(bench))
        for v0 in ["anchor", "gpt", "gemini"]:
            for chain in ["cf", "pm", "wf"]:
                for r in args.rounds:
                    cells.append(ev.EvalCell(bench, "v1_minimal", v0, chain, r))
        return cells

    print("=" * 72)
    print("73  Longformer Phase-1 completion (memory-safe)")
    print("=" * 72)
    print(f"  benchmarks : {args.benchmarks}")
    print(f"  seeds      : {args.seeds}")
    print(f"  rounds     : {args.rounds}   baseline={args.baseline}")
    print(f"  batch_size : {args.batch_size}   dtype={args.dtype}   device={device}")
    print()

    units = [(b, s) for b in args.benchmarks for s in args.seeds]
    t0 = time.monotonic()
    done = skipped = errored = 0

    for ui, (bench, seed) in enumerate(units, 1):
        cell_dir = ev._trained_cell_dir(bench, "longformer_large", seed)
        if not (cell_dir / "DONE").exists():
            print(f"[{ui}/{len(units)}] [SKIP] no trained model at "
                  f"{cell_dir.relative_to(REPO)}")
            skipped += 1
            continue

        out_dir = ev._eval_out_dir(bench, "longformer_large", seed, bench, "standard")
        res_path = out_dir / "results.json"
        if res_path.exists() and not args.no_resume:
            print(f"[{ui}/{len(units)}] {bench} seed{seed}: results.json present -> skip")
            skipped += 1
            continue

        print(f"\n[{ui}/{len(units)}] {bench} longformer_large seed{seed}  loading model...")
        try:
            kind, model, tok = ev._load_detector("longformer_large", cell_dir, det_cfg)
            if args.dtype == "bf16":
                model.to(torch.bfloat16)
            elif args.dtype == "fp16":
                model.half()
        except Exception as exc:  # noqa: BLE001
            print(f"   load failed: {type(exc).__name__}: {exc}")
            errored += 1
            continue

        cells = cells_for(bench)
        out_dir.mkdir(parents=True, exist_ok=True)
        pj = out_dir / "predictions.jsonl"
        if pj.exists():
            pj.unlink()  # fresh, matching 70_evaluate.py behaviour

        cell_results = []
        tc = time.monotonic()
        try:
            for i, ec in enumerate(cells, 1):
                r = ev._evaluate_cell(
                    cell=ec, detector_kind=kind, model_or_pipe=model,
                    tokenizer=tok, detector_cfg=det_cfg, chunking_cfg=chunk_cfg,
                    out_dir=out_dir, symmetric=False,
                )
                cell_results.append(r)
                el = time.monotonic() - tc
                eta = el / i * (len(cells) - i)
                if r["status"] == "ok":
                    au = r["metrics_mean_pool"]["auroc"]["point"]
                    n = r["metrics_mean_pool"]["n_total"]
                    print(f"   cell {i:2d}/{len(cells)}  {ec.cell_id:28s} "
                          f"auroc={au:.3f} n={n}  cell-ETA {eta:5.0f}s")
                else:
                    print(f"   cell {i:2d}/{len(cells)}  {ec.cell_id:28s} "
                          f"[{r['status']}]  cell-ETA {eta:5.0f}s")
            json.dump({
                "trained_on": bench, "arch": "longformer_large", "seed": seed,
                "eval_on": bench, "cells": cell_results,
                "completed_at": ev._utc_now(),
            }, open(res_path, "w"), indent=2, default=str)
            done += 1
        except Exception as exc:  # noqa: BLE001
            print(f"   eval failed: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()
            errored += 1
        finally:
            try:
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

        gel = time.monotonic() - t0
        eta_g = gel / ui * (len(units) - ui)
        print(f"   ({bench} seed{seed} done)  global {gel:.0f}s  ~{eta_g:.0f}s left")

    wall = time.monotonic() - t0
    print("\n" + "=" * 72)
    print(f"73 SUMMARY  done={done}  skipped={skipped}  errored={errored}  "
          f"wall={wall:.0f}s")
    print("Next: python scripts/87_statistical_analysis.py   "
          "(WELFake/GossipCop -> 42 cells, Longformer included)")
    print("=" * 72)
    return 0 if errored == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
