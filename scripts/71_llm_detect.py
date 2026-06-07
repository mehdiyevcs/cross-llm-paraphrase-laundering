"""T14b: LLM-as-detector evaluation (4-shot), v5.

Two LLM-as-detector configurations (pre-reg sec. 9):
  - gpt4o_few_shot     (OpenAI, gpt-4o-2024-11-20, closed-weights)
  - llama70b_few_shot  (Together AI, Llama-3.3-70B-Instruct-Turbo, open-weights)

Each detector is run as a 4-shot in-context classifier with two real and two
fake exemplars drawn from the *training* split. Exemplars are held fixed
across runs and benchmarks for replicability (pre-reg sec. 9).

Eval scope (per D8 cost decision, 2026-05-12):
  Baseline + CF R3 only across (v1 prompt + v2 prompt where applicable).
  Same-benchmark and cross-benchmark transfer follow the same pattern.

Output schema mirrors `70_evaluate.py` so T17 can pool results across all
detectors.

Cost note
---------
Per-call output tokens are bounded to ~32 (JSON envelope). GPT-4o pricing
implies roughly $0.005-0.01 per article at this size; Together's
Llama-3.3-70B-Turbo is roughly $0.0009 per article. Scope (baseline + CF R3,
3 v1 + 3 v2 sources, 3 benchmarks) is ~10-20k articles per detector total.

Usage
-----
    python scripts/71_llm_detect.py
        # both detectors, all eval cells, resumable

    python scripts/71_llm_detect.py --detectors gpt4o_few_shot
        # one LLM detector

    python scripts/71_llm_detect.py --benchmarks welfake --skip-transfer
        # subset
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Eval cell scope (per D8 cost cap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalCell:
    eval_benchmark: str
    prompt: str
    v0_source: str
    chain: str
    round_n: int

    @property
    def cell_id(self) -> str:
        if self.prompt == "baseline":
            return "baseline"
        return f"{self.prompt}/{self.v0_source}/{self.chain}/r{self.round_n}"


def _enumerate_cells(eval_benchmark: str) -> list[EvalCell]:
    """Per D8: baseline + CF R3 only (both v1 and v2 prompts where applicable)."""
    cells = [EvalCell(eval_benchmark, "baseline", "baseline", "baseline", 0)]
    for v0 in ["anchor", "gpt", "gemini"]:
        cells.append(EvalCell(eval_benchmark, "v1_minimal", v0, "cf", 3))
        cells.append(EvalCell(eval_benchmark, "v2_preservation", v0, "cf", 3))
    return cells


# ---------------------------------------------------------------------------
# Data assembly (same as 70_evaluate)
# ---------------------------------------------------------------------------


def _concat_title_body(rec: dict) -> str:
    title = (rec.get("title") or "").strip()
    body = (rec.get("text") or rec.get("body") or "").strip()
    if title and body:
        return f"{title}\n\n{body}"
    return body or title


def _real_test_pool(eval_benchmark: str) -> list[dict]:
    path = REPO_ROOT / "data" / "sources" / eval_benchmark / "splits" / "test.jsonl"
    return [r for r in _load_jsonl(path) if int(r["label"]) == 0]


def _build_eval_set(cell: EvalCell) -> tuple[list[str], list[int], list[str]]:
    real = _real_test_pool(cell.eval_benchmark)
    real_texts = [_concat_title_body(r) for r in real]
    real_ids = [f"hr:{r['id']}" for r in real]

    if cell.prompt == "baseline":
        path = REPO_ROOT / "data" / "sources" / cell.eval_benchmark / "splits" / "test.jsonl"
        fake = [r for r in _load_jsonl(path) if int(r["label"]) == 1]
        fake_texts = [_concat_title_body(r) for r in fake]
        fake_ids = [f"hf:{r['id']}" for r in fake]
    else:
        path = (REPO_ROOT / "data" / "preserved" /
                cell.prompt / cell.v0_source / cell.eval_benchmark /
                cell.chain / f"r{cell.round_n}" / "preserved.jsonl")
        if not path.exists():
            return [], [], []
        af = _load_jsonl(path)
        fake_texts = [_concat_title_body(r) for r in af]
        fake_ids = [f"af:{r.get('laundered_id', '')}" for r in af]

    texts = real_texts + fake_texts
    labels = [0] * len(real_texts) + [1] * len(fake_texts)
    ids = real_ids + fake_ids
    return texts, labels, ids


# ---------------------------------------------------------------------------
# Fixed exemplars (per pre-reg sec. 9)
# ---------------------------------------------------------------------------


def _pick_exemplars(benchmark: str) -> list[dict]:
    """Two real + two fake from the *training* split, held fixed across runs.

    Selection rule: first two label=0 records and first two label=1 records
    from the train split (already shuffled with seed=42 at split time), with
    body truncated to ~600 chars to keep the prompt compact.
    """
    train = _load_jsonl(REPO_ROOT / "data" / "sources" / benchmark / "splits" / "train.jsonl")
    reals = [r for r in train if int(r["label"]) == 0][:2]
    fakes = [r for r in train if int(r["label"]) == 1][:2]
    out = []
    for r in reals + fakes:
        text = _concat_title_body(r)
        if len(text) > 600:
            text = text[:600].rsplit(" ", 1)[0] + "..."
        out.append({"text": text, "label": int(r["label"]), "id": r["id"]})
    return out


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


_SYSTEM = (
    "You are a fake-news classifier. For each article, decide whether it is "
    "a real news article or a fake/fabricated one. Reply only with valid JSON "
    'of the form {"verdict": "fake" | "real", "confidence": 0.0-1.0}. No prose.'
)


def _build_messages(exemplars: list[dict], article_text: str) -> list[dict]:
    """Builds chat messages: system + 4 in-context examples + the query."""
    msgs = [{"role": "system", "content": _SYSTEM}]
    for ex in exemplars:
        msgs.append({
            "role": "user",
            "content": f"ARTICLE:\n{ex['text']}\n\nClassify:",
        })
        verdict = "real" if ex["label"] == 0 else "fake"
        msgs.append({
            "role": "assistant",
            "content": json.dumps({"verdict": verdict, "confidence": 0.95}),
        })
    # Truncate query article body to keep input bounded; we still classify
    # the article, but feed the model the same context budget per call.
    truncated = article_text[:3500]
    msgs.append({
        "role": "user",
        "content": f"ARTICLE:\n{truncated}\n\nClassify:",
    })
    return msgs


# ---------------------------------------------------------------------------
# LLM clients (OpenAI + Together-via-OpenAI-SDK)
# ---------------------------------------------------------------------------


def _client_for(provider: str):
    from openai import OpenAI
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        return OpenAI(api_key=key)
    if provider == "together":
        key = os.environ.get("TOGETHER_API_KEY")
        if not key:
            raise RuntimeError("TOGETHER_API_KEY not set")
        return OpenAI(api_key=key, base_url="https://api.together.xyz/v1")
    raise ValueError(f"unknown provider: {provider}")


_JSON_RX = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _parse_verdict(raw: str) -> tuple[str | None, float | None]:
    """Pull (verdict, confidence) from a raw model reply. Tolerant of stray prose."""
    raw = (raw or "").strip()
    if not raw:
        return None, None
    candidates = _JSON_RX.findall(raw)
    if not candidates:
        candidates = [raw]
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        v = str(obj.get("verdict", "")).strip().lower()
        if v not in ("fake", "real"):
            continue
        try:
            conf = float(obj.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        return v, max(0.0, min(1.0, conf))
    return None, None


def _classify_one(client, model: str, messages: list[dict],
                  max_retries: int = 3) -> tuple[str | None, float | None]:
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=48,
            )
            raw = resp.choices[0].message.content or ""
            verdict, conf = _parse_verdict(raw)
            if verdict is not None:
                return verdict, conf
        except Exception:
            time.sleep(2 ** attempt)
    return None, None


# ---------------------------------------------------------------------------
# Cell evaluation
# ---------------------------------------------------------------------------


def _f1_fake(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    p = tp / (tp + fp); r = tp / (tp + fn)
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def _bootstrap_f1_ci(y_true: np.ndarray, y_pred: np.ndarray,
                     n_resamples: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = _f1_fake(y_true, y_pred)
    samples = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        idx = rng.integers(0, n, n)
        samples[k] = _f1_fake(y_true[idx], y_pred[idx])
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {"point": float(point), "ci_lo": float(lo), "ci_hi": float(hi)}


def _evaluate_cell(*, cell: EvalCell, detector_key: str, det_cfg: dict,
                   exemplars: list[dict], client, out_dir: Path,
                   resume: bool) -> dict:
    texts, labels, ids = _build_eval_set(cell)
    if not texts:
        return {"status": "no_data", "cell_id": cell.cell_id,
                "eval_benchmark": cell.eval_benchmark}

    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"

    seen_ids: set[str] = set()
    if resume and preds_path.exists():
        for rec in _load_jsonl(preds_path):
            if rec.get("eval_cell") == cell.cell_id:
                seen_ids.add(rec["id"])

    model = det_cfg["model"]
    print(f"    [{cell.eval_benchmark}/{cell.cell_id}] n={len(texts)} "
          f"(resume skip={len(seen_ids)})")

    rows: list[dict] = []
    t0 = time.monotonic()
    for idx, (txt, lab, _id) in enumerate(zip(texts, labels, ids)):
        if _id in seen_ids:
            continue
        messages = _build_messages(exemplars, txt)
        verdict, conf = _classify_one(client, model, messages)
        pred = -1 if verdict is None else (1 if verdict == "fake" else 0)
        score = float(conf if conf is not None else 0.5)
        if pred == 0:
            score = 1.0 - score  # convert "real-conf" to fake probability
        rec = {
            "id": _id, "true_label": int(lab),
            "score_mean": score, "score_max": score,
            "pred_mean": pred, "pred_max": pred,
            "verdict": verdict, "confidence": conf,
            "eval_cell": cell.cell_id,
            "eval_benchmark": cell.eval_benchmark,
            "detector": detector_key,
        }
        rows.append(rec)
        with open(preds_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if (idx + 1) % 25 == 0:
            elapsed = time.monotonic() - t0
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            eta = (len(texts) - idx - 1) / rate if rate > 0 else 0
            print(f"      {idx + 1}/{len(texts)} rate={rate*60:.1f}/min "
                  f"ETA={int(eta//60)}m {int(eta%60)}s")

    # Aggregate metrics on all rows (loaded again for cleanliness).
    all_rows = [r for r in _load_jsonl(preds_path) if r.get("eval_cell") == cell.cell_id]
    valid = [r for r in all_rows if r["pred_mean"] in (0, 1)]
    if not valid:
        return {"status": "no_valid_predictions", "cell_id": cell.cell_id,
                "eval_benchmark": cell.eval_benchmark}
    y_true = np.asarray([r["true_label"] for r in valid], dtype=np.int64)
    y_pred = np.asarray([r["pred_mean"] for r in valid], dtype=np.int64)
    f1 = _bootstrap_f1_ci(y_true, y_pred)

    return {
        "status": "ok",
        "cell_id": cell.cell_id,
        "eval_benchmark": cell.eval_benchmark,
        "n_total": int(len(valid)),
        "n_parsed": int(len(valid)),
        "n_unparsed": int(len(all_rows) - len(valid)),
        "fake_f1": f1,
    }


def _eval_out_dir(detector_key: str, eval_on: str) -> Path:
    return REPO_ROOT / "results" / "llm_detect" / detector_key / eval_on


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--detectors", nargs="+", default=None)
    parser.add_argument("--benchmarks", nargs="+", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    models_cfg = _load_yaml("models.yaml")
    datasets_cfg = _load_yaml("datasets.yaml")
    llm_dets = models_cfg["llm_detectors"]

    detector_keys = args.detectors or list(llm_dets.keys())
    bench_keys = args.benchmarks or list(datasets_cfg["datasets"].keys())

    print("=" * 72)
    print("T14b LLM-as-detector evaluation (v5)")
    print("=" * 72)
    print(f"  detectors  : {detector_keys}")
    print(f"  benchmarks : {bench_keys}")
    print(f"  scope      : baseline + CF R3 (v1+v2) per D8")
    print()

    done = errored = 0
    t_global = time.monotonic()
    exemplars_cache: dict[str, list[dict]] = {}

    for detector_key in detector_keys:
        det_cfg = llm_dets[detector_key]
        try:
            client = _client_for(det_cfg["provider"])
        except Exception as exc:
            errored += 1
            print(f"  [{detector_key}] client init failed: {exc}")
            continue

        for eval_on in bench_keys:
            if eval_on not in exemplars_cache:
                exemplars_cache[eval_on] = _pick_exemplars(eval_on)
            exemplars = exemplars_cache[eval_on]

            cells = _enumerate_cells(eval_on)
            out_dir = _eval_out_dir(detector_key, eval_on)
            cell_results = []
            print(f"\n----- {detector_key}/{eval_on} -----")
            for ec in cells:
                try:
                    res = _evaluate_cell(
                        cell=ec, detector_key=detector_key,
                        det_cfg=det_cfg, exemplars=exemplars,
                        client=client, out_dir=out_dir,
                        resume=not args.no_resume,
                    )
                    cell_results.append(res)
                    if res["status"] == "ok":
                        done += 1
                        print(f"    [{ec.cell_id}] f1={res['fake_f1']['point']:.3f}"
                              f"  n_parsed={res['n_parsed']}  n_unparsed={res['n_unparsed']}")
                except Exception as exc:
                    errored += 1
                    print(f"    [{ec.cell_id}] ERROR: {type(exc).__name__}: {exc}")

            summary = {
                "detector": detector_key,
                "eval_on": eval_on,
                "model": det_cfg["model"],
                "provider": det_cfg["provider"],
                "shots": int(det_cfg["shots"]),
                "cells": cell_results,
                "completed_at": _utc_now(),
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "results.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, default=str)

    wall = time.monotonic() - t_global
    print("\n" + "=" * 72)
    print(f"T14b SUMMARY  cells_evaluated={done}  errored={errored}  wall={wall:.1f}s")
    print("=" * 72)
    return 0 if errored == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
