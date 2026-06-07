"""Live-status dashboard for v5 long-running tasks.

Scans every results/**/progress.json file and prints a per-task line with
a progress bar, completed/target counts, refused/flagged/failed splits,
calls-per-minute since start, and an ETA. Use under `watch` for a live
refreshing view:

    watch -n 5 python scripts/00_status.py

Run with --once for a single snapshot (default behaviour). Tasks whose
progress.json has not been updated for more than --stale-mins minutes
(default 30) are tagged STALE; finished tasks (completed >= target) are
tagged DONE.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"

BAR_WIDTH = 28


def _parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _bar(frac: float, width: int = BAR_WIDTH) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _fmt_eta(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:
        return "?"
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds/60)}m"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    return f"{h}h{m:02d}m"


def _load(path: Path) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _scan(results_root: Path) -> list[dict]:
    rows: list[dict] = []
    if not results_root.exists():
        return rows
    for p in sorted(results_root.rglob("progress.json")):
        d = _load(p)
        if not d or "task_id" not in d:
            continue
        d["_path"] = p
        rows.append(d)
    return rows


def _render(rows: list[dict], stale_mins: int) -> None:
    if not rows:
        print("No progress.json files found under results/. Nothing to report.")
        return

    now = datetime.now(timezone.utc)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        top = r["task_id"].split("/", 1)[0]
        groups.setdefault(top, []).append(r)

    total_target = 0
    total_completed = 0
    total_refused = 0
    total_flagged = 0
    total_failed = 0

    for top in sorted(groups):
        items = sorted(groups[top], key=lambda x: x["task_id"])
        print(f"\n== {top} ({len(items)} cells) ==")
        for r in items:
            tid = r["task_id"]
            tgt = int(r.get("total_target") or 0)
            done = int(r.get("completed") or 0)
            ref = int(r.get("refused") or 0)
            flg = int(r.get("flagged_anomalies") or 0)
            fail = int(r.get("failed") or 0)
            processed = done + ref + flg + fail
            try:
                started = _parse_ts(r["started_at"])
                last = _parse_ts(r["last_update_at"])
            except Exception:
                started = last = now
            elapsed = max((last - started).total_seconds(), 1e-3)
            rate = processed / elapsed * 60.0
            remaining = max(tgt - processed, 0)
            eta_s = remaining / max(rate / 60.0, 1e-6) if rate > 0 else float("nan")
            frac = (processed / tgt) if tgt else 0.0
            stale_for = (now - last).total_seconds() / 60.0
            tag = ""
            if tgt and processed >= tgt:
                tag = " DONE"
            elif stale_for > stale_mins:
                tag = f" STALE({int(stale_for)}m)"
            print(
                f"  {_bar(frac)} {processed:>5}/{tgt:<5} "
                f"({frac*100:5.1f}%) "
                f"acc={done:<4} ref={ref:<3} flg={flg:<3} err={fail:<2} "
                f"{rate:5.1f}/min ETA={_fmt_eta(eta_s):<6} {tid}{tag}"
            )
            total_target += tgt
            total_completed += done
            total_refused += ref
            total_flagged += flg
            total_failed += fail

    grand_processed = total_completed + total_refused + total_flagged + total_failed
    print("\n== overall ==")
    frac = grand_processed / total_target if total_target else 0.0
    print(
        f"  {_bar(frac)} {grand_processed:>6}/{total_target:<6} "
        f"({frac*100:5.1f}%) "
        f"acc={total_completed} ref={total_refused} "
        f"flg={total_flagged} err={total_failed}"
    )
    print(f"  snapshot at {now.isoformat(timespec='seconds')}")


def main() -> int:
    p = argparse.ArgumentParser(description="v5 status dashboard")
    p.add_argument("--stale-mins", type=int, default=30,
                   help="Mark a task STALE if progress.json older than N minutes (default 30).")
    args = p.parse_args()
    rows = _scan(RESULTS)
    _render(rows, args.stale_mins)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
