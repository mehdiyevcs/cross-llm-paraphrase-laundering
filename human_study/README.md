# `human_study/` — meaning-preservation validation (revision)

This folder contains **two separate validations** of whether cross-LLM laundering preserves the
meaning and truth status of the source articles. Read this first — the file names are easy to
confuse.

## 1. The HUMAN study (the study Reviewers 2 and 3 asked for)

Two graduate researchers independently annotated the full stratified n=338 sample, blind to the
judge labels, the scoring key, and each other.

| File | What it is |
|---|---|
| `human_study_annotation_sheet.csv` | the blank instrument given to each annotator |
| `human_study_annotation_sheet_completed.csv` | **the human results** — columns `*_annotator1`, `*_annotator2` |
| `CODEBOOK.md` | the annotation procedure and the two verbatim questions |
| `_scoring_key_DO_NOT_GIVE_TO_ANNOTATORS.json` | judge labels + per-stratum sampling probabilities (for scoring only; withheld during annotation) |
| `score_human_study.py` | scoring script (agreement, Gwet AC1, IPW rates) |
| **`HUMAN_ANNOTATION_RESULTS.md`** | **the human-study results write-up** |

**Human results:** preservation 98.1% / 99.0% (IPW), inter-annotator Gwet AC1 0.975; added-claim
converges (AC1 0.805) at ~43–47%, bracketed by the two production judges (primary 8.2%, secondary
73.2%); added claims concentrated in IFND.

## 2. The MODEL panel (out-of-family corroboration — NOT human)

An automated cross-check by three language-model agents **independent of both production judges**,
run over the same 338 pairs for breadth. **These are models, not people.**

| File | What it is |
|---|---|
| `run_agent_annotators.py` | script that ran the model panel |
| `annotator_A_*` | **model** — DeepSeek-V3 |
| `annotator_B_*` | **model** — Llama-3.3-70B (`*.gemini_partial.jsonl` = abandoned Gemini run, unused) |
| `annotator_C_*` | **model** — Qwen2.5-72B |
| `annotation_run*.log` | model run logs |
| `HUMAN_STUDY_RESULTS.md` | **despite its name, this documents the MODEL panel** (its header says so) |

> ⚠️ The `annotator_A/B/C_*` files (letters) are **model** output. The human data is only in
> `human_study_annotation_sheet_completed.csv` (columns `annotator1`/`annotator2`). Do not read the
> `_filled.csv` files as human — they are identical to the models' `_verdicts.jsonl`.
