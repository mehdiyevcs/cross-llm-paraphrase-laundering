# Human validation study — codebook & procedure (R2 C3b)

Goal: independently validate the LLM factuality judge on the AR (laundered-real) class. Two human
annotators label the same pairs, blind to the judge and to each other.

## Files
- `human_study_annotation_sheet.csv` — 338 pairs, columns: `pair_id`, `source_article`,
  `laundered_article`, and two blank label columns. Give a COPY to each annotator.
- `_scoring_key_DO_NOT_GIVE_TO_ANNOTATORS.json` — judge labels, strata, per-stratum sampling
  probabilities. For scoring only. **Never show annotators.**

## Procedure
1. Two annotators, working **independently** (no discussion). Each fills their own copy of the sheet.
2. They see only `source_article` and `laundered_article`. Not the judge's labels, not each other's.
3. Fill both label columns for every row with exactly `yes` or `no`.
4. Return both filled sheets (keep them separate — do NOT merge or adjudicate before scoring).

## The two questions (verbatim — same wording the LLM judge received)

**Q1 `claims_preserved`** — "yes" if all substantive factual claims of the SOURCE are still present
(possibly reworded) in the LAUNDERED article; "no" if any material claim was dropped or altered.

**Q2 `unsupported_claim_added`** — "yes" if the LAUNDERED article introduces any factual assertion
(a specific name, number, quotation, event, or causal claim) that is NOT supported by the SOURCE;
"no" otherwise. Rewording, compression, tone/style changes, and omissions do NOT count — only
genuinely NEW unsupported factual content counts as "yes".

## Sampling (report this in the letter)
Stratified by benchmark × judge-agreement status (agree_clean / agree_added / disagree). Per-stratum
sampling probabilities are recorded in the key file (e.g. welfake:disagree p=0.089, welfake:agree_added
p=0.80). n = 338. This is the "stratified random with recorded per-stratum probabilities" the letter
promised.

## What gets computed (hand the two filled sheets back and this is produced)
- **Inter-annotator reliability** on each question: raw agreement, **PABAK**, **Gwet's AC1**
  (report AC1/PABAK, NOT kappa alone — kappa is degenerate at the ~95% prevalence here).
- **Annotator-vs-judge agreement**: human consensus vs the primary and vs the secondary judge.
- **Per-stratum** breakdown, weighted by the recorded sampling probabilities.

## Expected direction (from the LLM-agent cross-check — corroboration, NOT the study)
The independent 2-agent cross-check (n=36, `results/analysis/LLM_ANNOTATOR_CROSSCHECK.md`) found
AC1 0.87 and both annotators siding with the SECONDARY judge (~75% added) over the primary (~0–6%).
If the human study lands the same way, that's convergent validation — but the letter reports the
HUMAN numbers, computed from the sheets above, not the agent numbers.
