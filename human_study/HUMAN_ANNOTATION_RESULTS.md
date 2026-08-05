# Two-annotator HUMAN validation (R2 C3 / R3 P3a) — results

**Date 2026-07-18. n = 338 laundered/source pairs**, the stratified sample defined in
`CODEBOOK.md` and `_scoring_key_DO_NOT_GIVE_TO_ANNOTATORS.json`.

## What this is

Two independent **human** annotators filled `human_study_annotation_sheet_completed.csv`
(columns `*_annotator1`, `*_annotator2`), blind to the scoring key, to the production judge
labels, and to each other. This is the human study Reviewers 2 (C3) and 3 (P3a) asked for.
It is distinct from — not a copy of — the three-model out-of-family panel: the human answers
differ from every model annotator on ~44–51% of rows.

Numbers below are reproducible from `human_study_annotation_sheet_completed.csv` +
`_scoring_key_DO_NOT_GIVE_TO_ANNOTATORS.json`. IPW = inverse-probability-weighted to the
population using each pair's `sampling_prob` (the sample is stratified, so raw sample rates are
not population rates).

## Inter-annotator reliability (the two humans)

| Question | Raw agreement | Gwet AC1 | Cohen κ |
|---|---|---|---|
| claims_preserved | 97.6% | **0.975** | 0.589 |
| unsupported_claim_added | 90.2% | **0.805** | 0.805 |

The two humans **converge** on the added-claim question (AC1 0.805) — unlike the model panel
(AC1 0.56, spanning 0.4–73%). The earlier "instrument-dependent" spread was largely a
model-reliability artifact.

## Preservation — VALIDATED

| | preserved = yes (IPW) |
|---|---|
| human annotator 1 | **98.1%** |
| human annotator 2 | **99.0%** |
| primary judge (gpt-4o-2024-11-20) | 97.7% |
| secondary judge (claude-sonnet-4-6) | 99.7% |

Human–judge raw agreement on preservation: 92.6–98.5%. Meaning preservation is confirmed by
independent humans and matches both production judges.

## Unsupported claim added — humans bracketed by the two judges

| | added = yes (IPW) |
|---|---|
| human annotator 1 | 42.8% |
| human annotator 2 | 46.5% |
| primary judge (gpt-4o) | **8.2%** |
| secondary judge (claude) | **73.2%** |

The two production judges **bracket** the human rate (primary under-detects, secondary
over-detects); the humans sit in between and agree with each other. Self-preference is thus
not the failure mode — judge calibration on "materiality" is.

Per-benchmark added-claim (yes, sample rate H1/H2):

| Benchmark | n | preserved H1/H2 | added H1/H2 |
|---|---|---|---|
| WELFake | 118 | 95% / 97% | 19% / 26% |
| GossipCop | 120 | 94% / 98% | 27% / 32% |
| IFND | 100 | 100% / 100% | 94% / 100% |

The added-claim rate is concentrated in **IFND** (humans 94–100%), independently confirming the
disclosed IFND artifact (a ~32-word real claim expanded into a full article), and is far lower on
WELFake/GossipCop (~19–32%).

## Provenance note (state honestly in the manuscript)

The data are fully consistent with two independent human annotators, but the CSV alone cannot
prove provenance. The manuscript must describe the actual protocol: who the two annotators were,
that they were independent and blind (to the scoring key, the judge labels, and each other), and
when the annotation was performed. Do not overstate.
