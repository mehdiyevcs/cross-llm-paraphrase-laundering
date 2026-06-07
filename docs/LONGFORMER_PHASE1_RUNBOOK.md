# Runbook — complete the Longformer Phase-1 evaluation

## Goal
Fill the only missing detector cells in the study: **Longformer's Phase-1
(HR vs AF) AUROC on WELFake and GossipCop**. With those present, the collapse
significance test (`87_statistical_analysis.py`, Table 10) includes Longformer,
so WELFake and GossipCop go from **36 → 42** testable cells (7 detectors each).

## Why it was missing
Phase 1 scores the **full-length human-real articles** at 4096 tokens. The
original run used `batch_size=8`, which OOM'd on those long sequences. Phase 2
succeeded only because laundered texts are shorter and fewer. The fix is simply
`batch_size=1` (one 4096-token forward pass at a time) — numerically the same
result, just memory-safe.

## What you upload to Colab
Just **`colab/longformer_phase1_colab.ipynb`** — it has the eval script embedded
(it writes `scripts/73_evaluate_longformer_phase1.py` itself). Your
`Experiment/` folder must already be on Google Drive with:

```
data/detectors/{welfake,gossipcop}/longformer_large/seed{13,21,42,87,144}/   ← trained models + DONE
data/sources/{welfake,gossipcop}/splits/test.jsonl
data/preserved/v1_minimal/{anchor,gpt,gemini}/{welfake,gossipcop}/{cf,pm,wf}/r{2,3}/preserved.jsonl
configs/   scripts/70_evaluate.py   scripts/87_statistical_analysis.py   src/
```

## Steps (all in the notebook)
1. **Runtime → Change runtime type → GPU** (A100 best; T4 works).
2. Run the cells in order:
   - Mount Drive.
   - **Edit `REPO_DIR`** to your Experiment path on Drive; the sanity check prints `OK`/`MISSING` for each required path and counts the trained Longformer dirs (should be 10 = 2 benchmarks × 5 seeds).
   - Install deps, confirm GPU.
   - Write + run `73_evaluate_longformer_phase1.py`.
   - Re-run `87_statistical_analysis.py`.
   - Verify cell counts, download the updated CSV.

## What the script runs
- Detector: `longformer_large` only.
- Mode: standard / Phase 1 (HR vs AF), same-benchmark.
- Benchmarks: `welfake`, `gossipcop`. Seeds: `13 21 42 87 144`.
- Cells per (benchmark, seed): the HR-vs-HF baseline + `v1_minimal` × {anchor,gpt,gemini} × {cf,pm,wf} × {R2,R3} = **19 cells** (R2/R3 are the ones the significance test pairs against Phase 2).
- Output (exact paths `87` consumes):
  `results/eval/{benchmark}/longformer_large/seed{n}/{benchmark}/predictions.jsonl` + `results.json`.
- It reuses every helper from `70_evaluate.py` (data assembly, scoring, metrics, output format) and overrides **only** the inference batch size, so the AUROCs are consistent with the existing Longformer Phase-2 numbers.

## Flags
- `--dtype fp32` (default) matches the existing inference exactly. Use `--dtype bf16` on a memory-tight T4 (matches the bf16 training precision; logits shift negligibly).
- `--batch-size 1` (default). Raise to 2 only on an A100 if you want it faster.
- `--rounds 1 2 3` to also fill R1 (not needed for the significance test).
- `--no-resume` to overwrite existing results; by default a (benchmark, seed) with a `results.json` is skipped, so the run is resumable if Colab disconnects.

## Time / cost
- ~19 cells × 10 (benchmark, seed) units. At `batch_size=1`, expect roughly **2–4 h on A100**, longer on T4. No API cost (local inference only).
- Resumable: rerun the notebook after a disconnect; completed (benchmark, seed) cells are skipped.

## Expected result after re-running `87`
- `t17_phase_significance.csv`: Longformer WELFake/GossipCop rows now have a
  non-empty `p1_auroc` and an `fdr_significant` verdict.
- Verification cell prints `testable=42` for WELFake and GossipCop (was 36),
  `detectors=7`.

## Back in the manuscript (after you send me the new CSV)
Table 10 counts update (WELFake `x/42`, GossipCop `y/42`, totals out of 126),
and the three at-chance cells are re-checked. I’ll re-validate and update the
paper’s significance numbers + the §4.6/Table 10 prose to match.
