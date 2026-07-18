"""Score the agent-annotator sheets against each other and against the judges.

Panel-aware. Primary annotators (the two the CODEBOOK asks for) are A and B; C is
an additional robustness annotator. Reads whatever annotator_{A,B,C}_verdicts.jsonl
exist.

Reads:
    annotator_{A,B,C}_verdicts.jsonl        (from run_agent_annotators.py)
    human_study_annotation_sheet.csv         (pairs, in order)
    _scoring_key_DO_NOT_GIVE_TO_ANNOTATORS.json

Writes:
    annotator_{A,B,C}_filled.csv             (sheet copies, labels filled)
    human_study_scoring.json                 (all numbers)

Metrics (per the CODEBOOK): inter-annotator reliability on each question
(raw agreement, Cohen kappa, PABAK, Gwet AC1); annotator/consensus vs primary and
secondary judge; per-stratum breakdown; inverse-probability-weighted population
rates. Plus a positive/negative-control sensitivity check per annotator, using the
agree_added / agree_clean strata (where the two production judges concur).
"""

from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
csv.field_size_limit(10_000_000)

SHEET = HERE / "human_study_annotation_sheet.csv"
KEY = HERE / "_scoring_key_DO_NOT_GIVE_TO_ANNOTATORS.json"

ANNOTATOR_MODELS = {
    "A": "deepseek/deepseek-chat",
    "B": "deepinfra/meta-llama/Llama-3.3-70B-Instruct",
    "C": "deepinfra/Qwen/Qwen2.5-72B-Instruct",
}


# ------------------------------------------------------------------ metrics
def raw_agreement(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a)


def _marg(labels, cat="yes"):
    return sum(x == cat for x in labels) / len(labels)


def cohen_kappa(a, b):
    po = raw_agreement(a, b)
    pa, pb = _marg(a), _marg(b)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe != 1 else 0.0


def pabak(a, b):
    return 2 * raw_agreement(a, b) - 1


def gwet_ac1(a, b):
    po = raw_agreement(a, b)
    pi = (_marg(a) + _marg(b)) / 2
    pe = 2 * pi * (1 - pi)
    return (po - pe) / (1 - pe) if pe != 1 else 1.0


def reliability(a, b):
    return {
        "n": len(a),
        "raw_agreement": round(raw_agreement(a, b), 4),
        "cohen_kappa": round(cohen_kappa(a, b), 4),
        "pabak": round(pabak(a, b), 4),
        "gwet_ac1": round(gwet_ac1(a, b), 4),
    }


def rate_yes(labels):
    return round(sum(x == "yes" for x in labels) / len(labels), 4) if labels else None


def agree_rate(x, y):
    return round(sum(a == b for a, b in zip(x, y)) / len(x), 4) if x else None


# ------------------------------------------------------------------ load
def read_verdicts(tag):
    p = HERE / f"annotator_{tag}_verdicts.jsonl"
    if not p.exists():
        return None
    d = {}
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("status") == "ok":
            d[r["pair_id"]] = r
    return d


def load():
    pairs = list(csv.DictReader(open(SHEET, newline="")))
    key = {k["pair_id"]: k for k in json.load(open(KEY))}
    ids = [p["pair_id"] for p in pairs]
    verdicts = {}
    for tag in ("A", "B", "C"):
        d = read_verdicts(tag)
        if d is None:
            continue
        missing = [i for i in ids if i not in d]
        if missing:
            raise SystemExit(f"Annotator {tag}: {len(missing)} pairs missing "
                             f"(e.g. {missing[:3]}). Not complete.")
        verdicts[tag] = d
    return pairs, key, verdicts, ids


def write_filled(pairs, verdicts, tag):
    out = HERE / f"annotator_{tag}_filled.csv"
    cols = ["pair_id", "source_article", "laundered_article",
            "claims_preserved_[yes/no]", "unsupported_claim_added_[yes/no]"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in pairs:
            v = verdicts[p["pair_id"]]
            w.writerow({
                "pair_id": p["pair_id"],
                "source_article": p["source_article"],
                "laundered_article": p["laundered_article"],
                "claims_preserved_[yes/no]": v["claims_preserved"],
                "unsupported_claim_added_[yes/no]": v["unsupported_claim_added"],
            })


# ------------------------------------------------------------------ main
def main():
    pairs, key, verdicts, ids = load()
    tags = list(verdicts)                       # e.g. ["A","B","C"]

    for t in tags:
        write_filled(pairs, verdicts[t], t)

    # label vectors, aligned to `ids`
    add = {t: [verdicts[t][i]["unsupported_claim_added"] for i in ids] for t in tags}
    pre = {t: [verdicts[t][i]["claims_preserved"] for i in ids] for t in tags}
    prim_add = [key[i]["primary_added"] for i in ids]
    sec_add = [key[i]["secondary_added"] for i in ids]
    prim_pre = [key[i]["primary_preserved"] for i in ids]
    sec_pre = [key[i]["secondary_preserved"] for i in ids]
    strat = [key[i]["stratum"] for i in ids]
    bench = [key[i]["benchmark"] for i in ids]
    prob = [key[i]["sampling_prob"] for i in ids]

    out = {"n": len(ids), "annotators": {t: ANNOTATOR_MODELS[t] for t in tags},
           "primary_annotators": [t for t in ("A", "B") if t in tags]}

    # marginal rates
    out["rates"] = {
        "unsupported_claim_added_yes": {
            **{f"annotator_{t}": rate_yes(add[t]) for t in tags},
            "primary_judge": rate_yes(prim_add), "secondary_judge": rate_yes(sec_add)},
        "claims_preserved_yes": {
            **{f"annotator_{t}": rate_yes(pre[t]) for t in tags},
            "primary_judge": rate_yes(prim_pre), "secondary_judge": rate_yes(sec_pre)},
    }

    # positive/negative control per annotator (agree_added / agree_clean strata)
    pc_idx = [k for k in range(len(ids)) if strat[k].endswith("agree_added")]
    nc_idx = [k for k in range(len(ids)) if strat[k].endswith("agree_clean")]
    out["controls"] = {
        "positive_control_n": len(pc_idx), "negative_control_n": len(nc_idx),
        "sensitivity_added_detected": {
            t: rate_yes([add[t][k] for k in pc_idx]) for t in tags},   # want high
        "false_add_on_clean": {
            t: rate_yes([add[t][k] for k in nc_idx]) for t in tags},   # want ~0
    }

    # pairwise inter-annotator reliability
    out["pairwise_reliability"] = {}
    for x, y in itertools.combinations(tags, 2):
        out["pairwise_reliability"][f"{x}-{y}"] = {
            "unsupported_claim_added": reliability(add[x], add[y]),
            "claims_preserved": reliability(pre[x], pre[y]),
        }

    # each annotator vs each judge
    out["annotator_vs_judge"] = {}
    for t in tags:
        out["annotator_vs_judge"][t] = {
            "added_vs_primary": agree_rate(add[t], prim_add),
            "added_vs_secondary": agree_rate(add[t], sec_add),
            "preserved_vs_primary": agree_rate(pre[t], prim_pre),
            "preserved_vs_secondary": agree_rate(pre[t], sec_pre),
        }

    # panel majority vote on added (odd # annotators -> strict majority)
    def majority(k):
        yes = sum(add[t][k] == "yes" for t in tags)
        return "yes" if yes * 2 > len(tags) else "no"
    maj = [majority(k) for k in range(len(ids))]
    out["panel_majority_added"] = {
        "added_yes": rate_yes(maj),
        "vs_primary": agree_rate(maj, prim_add),
        "vs_secondary": agree_rate(maj, sec_add),
    }

    # per-stratum, per annotator
    strata = defaultdict(list)
    for k in range(len(ids)):
        strata[strat[k]].append(k)
    out["per_stratum"] = {}
    for s, idxs in sorted(strata.items()):
        out["per_stratum"][s] = {
            "n": len(idxs), "sampling_prob": prob[idxs[0]],
            "added_yes": {t: rate_yes([add[t][k] for k in idxs]) for t in tags},
            "primary_added_yes": rate_yes([prim_add[k] for k in idxs]),
            "secondary_added_yes": rate_yes([sec_add[k] for k in idxs]),
        }

    # inverse-probability-weighted population added-rate, per annotator, per benchmark
    def ipw(labels, idxs):
        wsum = sum(1.0 / prob[k] for k in idxs)
        wnum = sum((labels[k] == "yes") / prob[k] for k in idxs)
        return round(wnum / wsum, 4) if wsum else None
    by_bench = defaultdict(list)
    for k in range(len(ids)):
        by_bench[bench[k]].append(k)
    out["ipw_added_rate"] = {}
    for t in tags:
        out["ipw_added_rate"][t] = {
            **{b: ipw(add[t], idxs) for b, idxs in sorted(by_bench.items())},
            "overall": ipw(add[t], list(range(len(ids)))),
        }
    for src, lab in (("primary", prim_add), ("secondary", sec_add)):
        out["ipw_added_rate"][f"judge_{src}"] = {
            **{b: ipw(lab, idxs) for b, idxs in sorted(by_bench.items())},
            "overall": ipw(lab, list(range(len(ids)))),
        }

    (HERE / "human_study_scoring.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
