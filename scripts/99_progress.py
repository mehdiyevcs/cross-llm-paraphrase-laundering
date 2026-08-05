"""Progress and ETA for the Track B regeneration pipeline.

Reads the corpus on disk, derives the expected total for each stage from what has already
been produced upstream (never a hard-coded guess), and estimates ETA from the throughput
observed between successive invocations.

    ../.venv/bin/python scripts/99_progress.py            # one snapshot
    ../.venv/bin/python scripts/99_progress.py --watch    # refresh every 60 s

Rate state is kept in results/analysis/.progress_state.json so ETA survives across calls.

Three things this bar is careful about, because earlier versions were not:

1. AR factuality covers all three benchmarks, not just WELFake. The 51_ re-judge runs over
   welfake, gossipcop and ifnd; a WELFake-only row reports 100% while gossipcop is mid-flight.
   AR verdicts are read from the v2 tree only — v1 and v2 coexist on disk under different
   materiality bars and must never be summed.

2. Laundering cannot reach 100% on a count ratio. Round r is seeded by round r-1's output and
   a refusal at any round removes the article from every later round, so the zero-attrition
   ceiling always exceeds the records produced. The stage is therefore judged complete by a
   structural predicate (every chain has all three round files), and the shortfall is reported
   as attrition rather than as work outstanding.

3. `sanity_flagged` is a usable verdict, not a rejection — it flags a hallucination in the
   judge's output, and dropping it biases the sample. Only errored/refused/parse_failed rows
   are unusable. Those are counted in the `lost` column: the resume logic keys on row id
   regardless of status, so they are never retried and never enter a statistic.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH = "welfake"
AR_BENCHES = ("welfake", "gossipcop", "ifnd")
AR_VERSION = "v2"
CHAINS = ("cf", "pm", "wf")
ROUNDS = (1, 2, 3)
JUDGE_ROUNDS = (2, 3)
JUDGES = ("primary", "secondary")
V0_SOURCES = ("anchor", "gpt", "gemini")
STATE = REPO_ROOT / "results" / "analysis" / ".progress_state.json"

# A verdict row that exists and can be used in a statistic. `sanity_flagged` belongs here:
# it marks a hallucination in the judge's reasoning, not a failure to judge.
USABLE = {"accepted", "sanity_flagged"}


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    n = 0
    with p.open("rb") as f:
        for _ in f:
            n += 1
    return n


def count_verdicts(p: Path) -> tuple[int, int]:
    """(rows written, rows that can never be used). Rows written == rows never retried."""
    if not p.exists():
        return 0, 0
    rows = lost = 0
    with p.open() as f:
        for line in f:
            rows += 1
            try:
                if json.loads(line).get("status") not in USABLE:
                    lost += 1
            except Exception:
                lost += 1
    return rows, lost


def v0_accepted(src: str) -> int:
    return count_lines(REPO_ROOT / "data" / "v0" / src / BENCH / "af.jsonl")


def _launder_path(src: str, c: str, r: int, bench: str = BENCH) -> Path:
    return (REPO_ROOT / "data" / "laundered" / "v1_minimal" / src / bench /
            c / f"r{r}" / "launder.jsonl")


def laundered(src: str) -> int:
    return sum(count_lines(_launder_path(src, c, r)) for c in CHAINS for r in ROUNDS)


def laundered_ceiling(src: str, n_v0: int) -> int:
    """Records the stage would emit if no article were ever refused mid-chain.

    Round 1 is seeded by the V0 corpus, rounds 2 and 3 by the previous round's output.
    This is an upper bound, not a target: real attrition makes it unreachable.
    """
    total = 0
    for c in CHAINS:
        prev = n_v0
        for r in ROUNDS:
            total += prev
            prev = count_lines(_launder_path(src, c, r)) or prev
    return total


def laundering_complete(src: str) -> bool:
    """Every chain carries all three round files, so no round is still outstanding."""
    return all(count_lines(_launder_path(src, c, r)) > 0 for c in CHAINS for r in ROUNDS)


def laundered_judgeable(src: str, bench: str = BENCH) -> int:
    """Articles a judge will see: rounds 2 and 3 only."""
    return sum(count_lines(_launder_path(src, c, r, bench))
               for c in CHAINS for r in JUDGE_ROUNDS)


def af_verdicts() -> tuple[int, int]:
    rows = lost = 0
    for j in JUDGES:
        for src in V0_SOURCES:
            for c in CHAINS:
                for r in JUDGE_ROUNDS:
                    a, b = count_verdicts(REPO_ROOT / "data" / "factuality" / j / "v1_minimal" /
                                          src / BENCH / c / f"r{r}" / "verdicts.jsonl")
                    rows += a
                    lost += b
    return rows, lost


def ar_verdicts(bench: str) -> tuple[int, int]:
    """v2 tree only. v1 verdicts coexist on disk and use a different materiality bar."""
    rows = lost = 0
    for j in JUDGES:
        for c in CHAINS:
            for r in JUDGE_ROUNDS:
                a, b = count_verdicts(REPO_ROOT / "data" / "factuality_ar" / AR_VERSION / j /
                                      "v1_minimal" / "ar" / bench / c / f"r{r}" / "verdicts.jsonl")
                rows += a
                lost += b
    return rows, lost


def stages() -> list[dict]:
    st: list[dict] = []

    v0_total = sum(v0_accepted(s) for s in V0_SOURCES)
    ar_total = v0_accepted("ar")
    st.append({"name": "V0 generation (fake)", "done": v0_total, "total": v0_total,
               "lost": 0, "note": "2,472 accepted of 3,000 attempted"})
    st.append({"name": "AR generation (real)", "done": ar_total, "total": ar_total,
               "lost": 0, "note": ""})

    # Laundering. A count ratio can never hit 100% here, so completeness is structural and
    # the gap to the zero-attrition ceiling is reported as attrition, not as work left.
    for label, srcs in (("fake side", V0_SOURCES), ("real side", ("ar",))):
        done = sum(laundered(s) for s in srcs)
        ceiling = sum(laundered_ceiling(s, v0_accepted(s)) for s in srcs)
        complete = all(laundering_complete(s) for s in srcs)
        dropped = max(0, ceiling - done)
        st.append({"name": f"Laundering — {label}",
                   "done": done,
                   "total": done if complete else ceiling,
                   "lost": 0,
                   "note": (f"{dropped:,} refused mid-chain" if complete
                            else f"incomplete; ceiling {ceiling:,}")})

    af_done, af_lost = af_verdicts()
    st.append({"name": "AF factuality (50_)",
               "done": af_done,
               "total": sum(laundered_judgeable(s) for s in V0_SOURCES) * 2,
               "lost": af_lost, "note": "welfake, 2 judges x R2/R3"})

    for bench in AR_BENCHES:
        done, lost = ar_verdicts(bench)
        st.append({"name": f"AR factuality (51_) {bench}",
                   "done": done,
                   "total": laundered_judgeable("ar", bench) * 2,
                   "lost": lost, "note": f"{AR_VERSION}, 2 judges x R2/R3"})
    return st


def bar(frac: float, width: int = 32) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "█" * filled + "·" * (width - filled)


def human(seconds: float) -> str:
    if seconds != seconds or seconds in (float("inf"), 0) or seconds < 0:
        return "—"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def snapshot() -> None:
    now = time.time()
    prev = {}
    if STATE.exists():
        try:
            prev = json.loads(STATE.read_text())
        except Exception:
            prev = {}
    prev_t = prev.get("_t", 0.0)
    dt = now - prev_t if prev_t else 0.0

    st = stages()
    print("=" * 104)
    print("TRACK B — regeneration + symmetric AR controls".ljust(68) + time.strftime("%H:%M:%S"))
    print("=" * 104)
    print(f"{'stage':<34}{'progress':<34}{'done / total':>20}{'lost':>7}{'rate':>9}{'ETA':>8}")
    print("-" * 104)

    etas = []
    new_state = {"_t": now}
    for s in st:
        done, total = s["done"], s["total"]
        new_state[s["name"]] = done
        frac = done / total if total else 0.0
        rate = None
        eta = float("nan")
        if dt > 5 and s["name"] in prev:
            delta = done - prev[s["name"]]
            if delta > 0:
                rate = delta / dt                       # units per second
                eta = max(0, total - done) / rate
                etas.append(eta)
        rate_s = f"{rate*60:.0f}/m" if rate else ("done" if frac >= 0.999 else "—")
        status = "✅" if frac >= 0.999 else ("⏳" if rate else "☐ ")
        lost_s = f"{s['lost']:,}" if s["lost"] else "—"
        print(f"{status} {s['name']:<32}{bar(frac)} {frac*100:5.1f}%"
              f"{done:>12,} /{total:>7,}{lost_s:>7}{rate_s:>9}{human(eta):>8}")
    print("-" * 104)

    remaining_total = sum(max(0, s["total"] - s["done"]) for s in st)
    done_total = sum(min(s["done"], s["total"]) for s in st)
    grand = sum(s["total"] for s in st)
    print(f"  overall {bar(done_total / grand if grand else 0)} "
          f"{100*done_total/grand if grand else 0:5.1f}%   "
          f"{done_total:,} / {grand:,} units   ({remaining_total:,} left)")
    if etas:
        print(f"  slowest running stage ETA: {human(max(etas))}")
    else:
        print("  no active stage — run 99_progress.py again in a minute to measure throughput")

    total_lost = sum(s["lost"] for s in st)
    if total_lost:
        print(f"\n  ⚠ {total_lost:,} verdict rows are unusable (errored/refused/parse_failed) and "
              f"will never be retried:\n    the resume logic keys on row id regardless of status. "
              f"Strip them to re-judge.")

    print("\n  Remaining after this pipeline (all GPU, all Colab):")
    for t in ("retrain WELFake detectors (60_)",
              "73_evaluate_longformer_phase1.py — restores the 126-cell FDR family",
              "70_evaluate.py, then re-run 87_ 88_ 94_ 95_ 96_",
              "62_learning_curve.py  (~4-6 h A100)",
              "adversarial control    (32_/40_ API, then 61_/72_ on A100)"):
        print(f"    ☐ {t}")

    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(new_state))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--watch", action="store_true", help="refresh every 60 s")
    a = ap.parse_args()
    if not a.watch:
        snapshot()
        return 0
    try:
        while True:
            print("\033[2J\033[H", end="")
            snapshot()
            time.sleep(60)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
