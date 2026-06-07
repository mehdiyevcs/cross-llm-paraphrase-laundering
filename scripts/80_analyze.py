"""Aggregate analysis of evaluation results.

Reads every data/eval/{benchmark}/{arch}_{regime}/results.json and
produces the headline statistics, tables, and plots the paper needs.

Outputs (all under data/analysis/):
    summary_table.csv        one row per (benchmark, arch, regime, cell)
    depth_slopes.csv         linear-fit slope of F1 vs depth per chain per detector
    ordering_gap.csv         paired CF-R2 minus PM-R2 F1 per (benchmark, detector)
    family_gap.csv           paired CF-R2 minus WF-R2 F1 per (benchmark, detector)
    fisher_combined.csv      Fisher's method combining per-benchmark p-values
    plots/f1_depth_{b}_{a}.png    F1 vs depth curves per benchmark per detector
    plots/forest_ordering.png     forest plot of CF-R2 - PM-R2 gap
    plots/forest_family.png       forest plot of CF-R2 - WF-R2 gap

Assumes scripts/70_evaluate.py has already written results.json files.

Usage
-----
    .venv/bin/python scripts/80_analyze.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

OUT_DIR = REPO_ROOT / "data" / "analysis"
PLOT_DIR = OUT_DIR / "plots"


def load_yaml(name: str) -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def discover_results() -> list[dict]:
    """Return every results.json as a dict."""
    base = REPO_ROOT / "data" / "eval"
    if not base.exists():
        return []
    out = []
    for p in base.glob("*/*/results.json"):
        with p.open() as f:
            out.append(json.load(f))
    return out


def cell_depth(name: str) -> int:
    """Extract numeric depth from a cell name like 'laundered_cf_r2' or 'ai_r0'."""
    m = re.search(r"r(\d+)$", name)
    if m:
        return int(m.group(1))
    return -1


def cell_chain(name: str) -> str | None:
    """Extract chain id from cell names like 'laundered_cf_r1'."""
    m = re.match(r"laundered_(cf|pm|wf)_r\d+", name)
    return m.group(1).upper() if m else None


def write_summary_table(results: list[dict]) -> None:
    path = OUT_DIR / "summary_table.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "benchmark", "arch", "regime", "cell",
            "n_positive", "n_negative",
            "accuracy", "acc_ci_low", "acc_ci_high",
            "f1", "f1_ci_low", "f1_ci_high",
            "auroc", "auroc_ci_low", "auroc_ci_high",
        ])
        for r in results:
            for name, c in r["cells"].items():
                w.writerow([
                    r["benchmark"], r["arch"], r["regime"], name,
                    c["n_positive"], c["n_negative"],
                    c["accuracy"], c["accuracy_ci95"][0], c["accuracy_ci95"][1],
                    c["f1"], c["f1_ci95"][0], c["f1_ci95"][1],
                    c["auroc"], c["auroc_ci95"][0], c["auroc_ci95"][1],
                ])
    print(f"  wrote {path}")


def fit_depth_slopes(results: list[dict]) -> list[dict]:
    """For each (benchmark, arch, chain), fit a linear regression of F1 vs depth."""
    out = []
    for r in results:
        per_chain: dict[str, list[tuple[int, float]]] = {"CF": [], "PM": [], "WF": []}
        # ai_r0 point (depth 0) counts for every chain
        r0_f1 = None
        for name, c in r["cells"].items():
            if name == "ai_r0":
                r0_f1 = c["f1"]
        for name, c in r["cells"].items():
            chain = cell_chain(name)
            if chain is None:
                continue
            per_chain[chain].append((cell_depth(name), c["f1"]))
        for chain, pts in per_chain.items():
            if r0_f1 is not None:
                pts.append((0, r0_f1))
            if len(pts) < 2:
                continue
            xs = np.array([p[0] for p in pts], dtype=float)
            ys = np.array([p[1] for p in pts], dtype=float)
            slope, intercept = np.polyfit(xs, ys, 1)
            # bootstrap CI on slope
            rng = np.random.default_rng(42)
            slopes = []
            for _ in range(1000):
                idx = rng.integers(0, len(xs), size=len(xs))
                if len(set(xs[idx])) < 2:
                    continue
                sb, _ = np.polyfit(xs[idx], ys[idx], 1)
                slopes.append(sb)
            if slopes:
                low, high = np.percentile(slopes, [2.5, 97.5])
            else:
                low, high = (float("nan"), float("nan"))
            out.append({
                "benchmark": r["benchmark"],
                "arch": r["arch"],
                "regime": r["regime"],
                "chain": chain,
                "slope": float(slope),
                "intercept": float(intercept),
                "slope_ci_low": float(low),
                "slope_ci_high": float(high),
                "n_points": len(pts),
            })
    path = OUT_DIR / "depth_slopes.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "benchmark", "arch", "regime", "chain", "slope",
            "slope_ci_low", "slope_ci_high", "intercept", "n_points",
        ])
        w.writeheader()
        for row in out:
            w.writerow(row)
    print(f"  wrote {path}")
    return out


def compute_gap(results: list[dict], cell_a: str, cell_b: str, out_name: str) -> list[dict]:
    """F1(cell_a) minus F1(cell_b) per (benchmark, arch), with CI-based confidence via the CI intervals."""
    rows = []
    for r in results:
        a = r["cells"].get(cell_a)
        b = r["cells"].get(cell_b)
        if not a or not b:
            continue
        gap = a["f1"] - b["f1"]
        # conservative CI on a difference of two CI intervals
        lo = a["f1_ci95"][0] - b["f1_ci95"][1]
        hi = a["f1_ci95"][1] - b["f1_ci95"][0]
        rows.append({
            "benchmark": r["benchmark"],
            "arch": r["arch"],
            "regime": r["regime"],
            "cell_a": cell_a,
            "cell_b": cell_b,
            "f1_a": a["f1"],
            "f1_b": b["f1"],
            "gap": gap,
            "gap_ci_low": lo,
            "gap_ci_high": hi,
        })
    path = OUT_DIR / out_name
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "benchmark", "arch", "regime", "cell_a", "cell_b",
            "f1_a", "f1_b", "gap", "gap_ci_low", "gap_ci_high",
        ])
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"  wrote {path}")
    return rows


def fisher_combined_p(p_values: list[float]) -> tuple[float, float]:
    """Fisher's method to combine independent p-values."""
    from scipy.stats import chi2

    ps = [p for p in p_values if 0 < p <= 1]
    if not ps:
        return (float("nan"), float("nan"))
    chi2_stat = -2.0 * sum(np.log(p) for p in ps)
    df = 2 * len(ps)
    combined_p = 1.0 - chi2.cdf(chi2_stat, df)
    return float(chi2_stat), float(combined_p)


def _gap_to_pvalue(gap: float, ci_low: float, ci_high: float) -> float:
    """Convert an effect estimate and its 95% CI into a crude p-value for a two-sided test that gap == 0.

    Assumes the CI is approximately symmetric around the point estimate.
    p is derived from the z implied by gap / SE where SE = (ci_high - ci_low) / (2 * 1.96).
    """
    from scipy.stats import norm

    half_width = (ci_high - ci_low) / 2.0
    if half_width <= 0:
        return 1.0
    se = half_width / 1.96
    if se == 0:
        return 1.0
    z = abs(gap / se)
    return 2.0 * (1.0 - norm.cdf(z))


def write_fisher_summary(rows: list[dict], label: str, out_path: Path) -> None:
    """Group gap rows by arch; compute Fisher combined p across benchmarks per arch."""
    by_arch: dict[str, list[dict]] = {}
    for row in rows:
        by_arch.setdefault(row["arch"], []).append(row)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arch", "n_benchmarks", "per_benchmark_p", "fisher_chi2", "fisher_combined_p"])
        for arch, recs in by_arch.items():
            per_p = [_gap_to_pvalue(r["gap"], r["gap_ci_low"], r["gap_ci_high"]) for r in recs]
            chi2_stat, combined_p = fisher_combined_p(per_p)
            w.writerow([
                arch,
                len(recs),
                ";".join(f"{p:.4g}" for p in per_p),
                f"{chi2_stat:.4g}",
                f"{combined_p:.4g}",
            ])
    print(f"  wrote {out_path} ({label})")


def plot_f1_depth(results: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for r in results:
        fig, ax = plt.subplots(figsize=(5, 4))
        per_chain: dict[str, list[tuple[int, float, float, float]]] = {"CF": [], "PM": [], "WF": []}
        r0_f1 = None
        r0_ci = None
        for name, c in r["cells"].items():
            if name == "ai_r0":
                r0_f1 = c["f1"]
                r0_ci = c["f1_ci95"]
        for name, c in r["cells"].items():
            chain = cell_chain(name)
            if chain is None:
                continue
            per_chain[chain].append((cell_depth(name), c["f1"], c["f1_ci95"][0], c["f1_ci95"][1]))
        for chain, pts in per_chain.items():
            if not pts:
                continue
            if r0_f1 is not None:
                pts = [(0, r0_f1, r0_ci[0], r0_ci[1])] + pts
            pts.sort(key=lambda x: x[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            lo = [p[2] for p in pts]
            hi = [p[3] for p in pts]
            ax.plot(xs, ys, "-o", label=chain)
            ax.fill_between(xs, lo, hi, alpha=0.15)
        ax.set_xlabel("Chain depth (R)")
        ax.set_ylabel("Fake-class F1")
        ax.set_title(f"{r['benchmark']} / {r['arch']} / {r['regime']}")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend()
        path = PLOT_DIR / f"f1_depth_{r['benchmark']}_{r['arch']}_{r['regime']}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  wrote {path}")


def plot_forest(rows: list[dict], title: str, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        print(f"  no rows for {title}; skip")
        return

    labels = [f"{r['benchmark']}/{r['arch']}" for r in rows]
    gaps = [r["gap"] for r in rows]
    los = [r["gap_ci_low"] for r in rows]
    his = [r["gap_ci_high"] for r in rows]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(labels) + 2))
    for i, (g, lo, hi) in enumerate(zip(gaps, los, his)):
        ax.plot([lo, hi], [i, i], "k-")
        ax.plot(g, i, "ko")
    ax.axvline(0, color="gray", linestyle=":")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("F1 difference (cell_a - cell_b)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> int:
    results = discover_results()
    if not results:
        print("no evaluation results found; run scripts/70_evaluate.py first")
        return 1

    print(f"found {len(results)} evaluation result files")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- summary table ---")
    write_summary_table(results)

    print("\n--- depth slopes ---")
    slopes = fit_depth_slopes(results)

    print("\n--- ordering gap (CF-R2 - PM-R2) ---")
    ordering_rows = compute_gap(results, "laundered_cf_r2", "laundered_pm_r2", "ordering_gap.csv")

    print("\n--- family gap (CF-R2 - WF-R2) ---")
    family_rows = compute_gap(results, "laundered_cf_r2", "laundered_wf_r2", "family_gap.csv")

    print("\n--- Fisher combined p-values ---")
    write_fisher_summary(ordering_rows, "CF vs PM at R2", OUT_DIR / "fisher_ordering.csv")
    write_fisher_summary(family_rows, "CF vs WF at R2", OUT_DIR / "fisher_family.csv")

    print("\n--- depth curves ---")
    plot_f1_depth(results)

    print("\n--- forest plots ---")
    plot_forest(ordering_rows, "Ordering effect: F1(CF R2) - F1(PM R2)", PLOT_DIR / "forest_ordering.png")
    plot_forest(family_rows, "Family effect: F1(CF R2) - F1(WF R2)", PLOT_DIR / "forest_family.png")

    print(f"\nall outputs under {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
