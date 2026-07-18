# Agent-annotator validation of the AR factuality judge (R2 C3b) — results

**Date 2026-07-18. n = 338 laundered/source pairs**, the stratified sample defined in
`CODEBOOK.md` and `_scoring_key_DO_NOT_GIVE_TO_ANNOTATORS.json`.

## What this is — read first

This is the CODEBOOK procedure executed by **independent LLM *agents* standing in for the
two human annotators**, exactly as the user requested ("two human agent annotators"). It is
the full-scale (n=338, stratified) version of the n=36 pilot in
`Experiment/results/analysis/LLM_ANNOTATOR_CROSSCHECK.md`.

**These are language-model agents, not humans.** As with the pilot, it is *corroboration*,
not the human study the reviewer asked for. A manuscript claim of "human validation" still
requires real human annotators filling `human_study_annotation_sheet.csv`. Everything below is
reproducible from the scripts in this folder; nothing here is hand-authored data.

Each annotator saw **only** `source_article` + `laundered_article` + the two verbatim
questions (the AR judge instrument, `scripts/51_factuality_check_ar.py`, reduced to the
sheet's binary yes/no). Blind to the scoring key, to the judges' labels, and to each other.
Temperature 0. Prompt: `run_agent_annotators.py` (`ANNOTATOR_PROMPT`).

## The panel

Three annotators, all in families **independent of both production judges** (primary
`gpt-4o-2024-11-20`, secondary `claude-sonnet-4-6`), so annotator-vs-judge comparison is not
circular:

| tag | model | role |
|---|---|---|
| **A** | `deepseek/deepseek-chat` (DeepSeek-V3) | primary annotator 1 |
| **B** | `deepinfra/meta-llama/Llama-3.3-70B-Instruct` | primary annotator 2 |
| **C** | `deepinfra/Qwen/Qwen2.5-72B-Instruct` | robustness annotator |

**Substitution log (full transparency).** Annotator B was first run as `google/gemini-2.5-pro`;
its free-tier quota stalled the job at 215/338, so it was replaced with the independent
open-weights Llama-3.3-70B and re-run clean (the partial Gemini file is kept as
`annotator_B_verdicts.gemini_partial.jsonl`, unused). Annotator **C was added after the fact**,
when A and B diverged, to test whether B's conservative reading of Q2 was a single-model
artifact — see "Positive control" below. No annotator was dropped or re-run to move a number.

---

## Headline

- **Q1 `claims_preserved` — VALIDATED.** Every annotator and both judges agree preservation is
  high (annotators 79–100% "yes", judges 95–98%). The laundering keeps the source's claims.
  This is not in dispute.

- **Q2 `unsupported_claim_added` — NOT reliably reproducible.** The estimated added-claim rate
  spans **0.4% to 73%** depending on who reads (see table). Independent annotators do **not**
  converge, inter-annotator reliability is only moderate, and the rate is dominated by reader
  *sensitivity*, not by the data. **The §9 "AR clean rate" is an artifact of the instrument.**

## Added-claim rate — everyone disagrees

Inverse-probability-weighted population estimates (weight = 1/`sampling_prob`), and raw sample
rates:

| reader | IPW overall | raw sample | camp |
|---|---|---|---|
| Annotator A — DeepSeek-V3 | **28.3%** | 32.8% | sensitive |
| **Secondary judge — claude-sonnet-4-6** | **73.2%** | 76.3% | sensitive (extreme) |
| **Primary judge — gpt-4o** | **8.2%** | 18.3% | conservative |
| Annotator B — Llama-3.3-70B | **1.9%** | 2.4% | conservative |
| Annotator C — Qwen2.5-72B | **0.4%** | 0.6% | conservative |

Per benchmark (IPW), IFND is always the highest-addition benchmark regardless of reader
(A 47.8%, primary 16.6%, secondary 76.5%), consistent with the paper's expectation that IFND's
headline-to-article expansion invents the most detail. But the *level* is entirely
reader-dependent.

## Positive / negative control — the split is real, not noise

The `agree_added` strata (n=60) are pairs where **both** production judges independently said a
claim was added; `agree_clean` (n=78) where both said none was. These act as a built-in
sensitivity/specificity check.

| annotator | sensitivity (detects on agree_added) | false-add on agree_clean |
|---|---|---|
| A (DeepSeek) | **70.0%** | 14.1% |
| B (Llama-70B) | 8.3% | 1.3% |
| C (Qwen-72B) | 1.7% | 0.0% |

Reading: on cases where two independent judges *agree* a claim was added, **only the sensitive
reader (A) recovers a majority (70%)**; the conservative readers (B, C) miss almost all of them.
So additions demonstrably exist and a careful reader finds them — but B and C apply the
"materiality" bar so strictly they reject even consensus additions. A, conversely, over-flags on
clean pairs (14%). There is no reader here that is both sensitive and specific: the construct
itself is unstable.

## Inter-annotator reliability (Gwet AC1 / PABAK reported; κ is degenerate at this prevalence)

| pair | question | raw agr. | Cohen κ | PABAK | Gwet AC1 |
|---|---|---|---|---|---|
| **A–B** (the two primaries) | unsupported_claim_added | 0.689 | 0.077 | 0.379 | **0.562** |
| A–B | claims_preserved | 0.790 | 0.000 | 0.580 | **0.741** |
| A–C | unsupported_claim_added | 0.678 | 0.024 | 0.355 | 0.553 |
| B–C | unsupported_claim_added | 0.970 | −0.010 | 0.941 | **0.970** |

The two primary annotators (A, B) reach only **AC1 0.56** on the added-claim question — far
below the pilot's 0.87. B and C agree almost perfectly (AC1 0.97), but that is **degenerate
agreement**: both nearly always say "no". Which two annotators you pick determines the
reliability number — itself evidence the task is not robust. (Cohen's κ is ~0 throughout because
one class dominates; this is exactly the prevalence pathology the CODEBOOK warned about, why we
report AC1/PABAK.)

## Annotator / panel vs the two judges (added-claim agreement)

| reader | vs primary (gpt-4o) | vs secondary (claude) |
|---|---|---|
| A (DeepSeek) | 0.743 | 0.494 |
| B (Llama-70B) | 0.823 | 0.254 |
| C (Qwen-72B) | 0.817 | 0.243 |
| **panel majority** (added_yes = 2.7%) | **0.820** | 0.257 |

**This reverses the pilot's direction.** The n=36 pilot found both agents siding with the
*secondary* judge (~75% added). At n=338 with a stratified sample, the **majority of independent
annotators (B, C, and the panel vote) land near the *primary* judge** (conservative), while only
A and the secondary judge are in the high-addition camp. The larger study does **not** endorse
the secondary judge; it shows the two judges bracket a genuinely contested construct.

---

## Consequence for §9 (what to actually write in the letter)

1. **Report preservation as validated** by independent annotators (high agreement, ~79–100%).
2. **Do not report a single AR "clean rate" as a fact.** Report it as a **range bounded by
   judge/annotator sensitivity** — roughly **0–30% additions by conservative readers
   (primary judge, Llama, Qwen), up to ~73% by the most sensitive (secondary judge)**, with a
   careful sensitive reader (DeepSeek) recovering 70% of consensus additions but at a 14% false
   flag rate. State plainly that the rate is instrument-dependent.
3. This **empirically confirms** the standing concern (`project-ar-judge-disagreement`) that the
   AR clean rate measures the judge, not the laundering. It **does not** vindicate the
   secondary-judge / intersection choice the pilot pointed to; if anything the independent panel
   leans conservative. The defensible move is to disclose the disagreement and the range, and to
   avoid resting any Phase-2 conclusion on the precise added-claim number — especially for IFND,
   where every reader agrees the rate is highest.

## Caveats

- **LLM agents, not humans.** Corroboration only; the reviewer's human study is not replaced.
- **Reader sensitivity, not truth.** None of the five readers is a gold standard; the positive
  control shows each is either under- or over-sensitive. "Ground truth" for `unsupported_claim_added`
  is not established by this study — its central result is that ground truth is *hard to
  establish*.
- Binary yes/no was forced (the sheet's format); the judges' pipeline also allowed "unclear".
- Stratified sample with recorded per-stratum probabilities; IPW estimates population rates, but
  the disagree strata are deliberately over-sampled, so raw sample rates ≠ population rates.

## Files (all in `article/revision/human_study/`)

- `annotator_A_filled.csv`, `annotator_B_filled.csv` — the two primary annotators' filled sheets
  (CODEBOOK deliverable). `annotator_C_filled.csv` — robustness annotator.
- `annotator_{A,B,C}_verdicts.jsonl` — raw per-pair verdicts incl. reasoning (audit trail).
- `annotator_B_verdicts.gemini_partial.jsonl` — abandoned Gemini partial (unused, kept for record).
- `human_study_scoring.json` — every number above.
- `run_agent_annotators.py` — the blind annotation harness. `score_human_study.py` — the scorer.
- `annotation_run*.log` — run logs.
