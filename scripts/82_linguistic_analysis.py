"""T16b: laundering drift analysis + article figures, v5.

Consumes data/analysis/linguistic/features_v5.csv (from 81) and produces
the figures and tables that show *what changed* across paraphrase
laundering: style drifts, content is preserved.

Drift metrics (per laundered doc, lineage-joined on claim_id + v0_source)
-------------------------------------------------------------------------
  style_dist_v0   : Euclidean distance in z-scored style space to the
                    matching V0 doc (the laundering input).
  style_dist_hf   : same, to the matching HF source doc.
  content_jac_v0  : Jaccard of content lemmas vs V0.
  ne_jac_v0       : Jaccard of named entities vs V0.
  content_jac_hf  : Jaccard of content lemmas vs HF.
  ne_jac_hf       : Jaccard of named entities vs HF.

Figures (PNG, into slides/charts/)
----------------------------------
  F1_drift_trajectory.png    style distance vs content Jaccard, V0->R1->R2->R3
  F2_feature_heatmap.png     per-feature standardised shift vs HF, all conditions
  F3_style_content_scatter   style drift vs content retention, decoupling plot
  F4_feature_distributions   violin plots of key features across conditions
  F5_prompt_ablation.png     v1 vs v2 prompt drift on the CF chain
  F6_chain_comparison.png    per-chain style drift + content retention at R3
  F7_pipeline_from_HF.png    full HF -> V0 -> R1 -> R2 -> R3 trajectory,
                             anchored on the human-fake source

Anchoring note: F1/F3/F5/F6 anchor on V0 (isolate what *laundering* did).
F2/F4 are HF-anchored already (shift/distribution vs HF). F7 shows the
complete HF-origin journey, separating the V0-generation step from the
laundering steps.

Tables (CSV, into data/analysis/linguistic/tables/)
---------------------------------------------------
  T1_feature_profile.csv     feature means per condition + KS test vs HF
  T2_drift_summary.csv       style/content drift per benchmark x chain x round
  T3_top_shifted_features.csv features ranked by |standardised shift| HF->R3

Usage
-----
    python scripts/82_linguistic_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
FEAT = ROOT / "data" / "analysis" / "linguistic"
CHARTS = ROOT.parent / "slides" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
TABLES = FEAT / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 220,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})

# Style features: register-bearing, prompt-independent. Length is excluded
# because V0/laundering prompts target a fixed length window.
STYLE_FEATURES = [
    "avg_sent_len", "ttr",
    "noun_pct", "verb_pct", "adj_pct", "adv_pct", "pron_pct", "det_pct",
    "dep_dist",
    "excl_per_1k", "q_per_1k", "comma_per_1k", "caps_per_1k",
    "profanity_per_1k", "hedge_per_1k", "certain_per_1k",
    "vader_compound", "vader_pos", "vader_neg",
]

ALL_FEATURES = ["n_tokens", "n_sents"] + STYLE_FEATURES

FEATURE_FAMILIES = {
    "Length": ["n_tokens", "n_sents", "avg_sent_len"],
    "Lexical": ["ttr"],
    "Syntax (POS)": ["noun_pct", "verb_pct", "adj_pct", "adv_pct", "pron_pct", "det_pct"],
    "Syntax (dep)": ["dep_dist"],
    "Punctuation": ["excl_per_1k", "q_per_1k", "comma_per_1k", "caps_per_1k"],
    "Affective": ["profanity_per_1k", "hedge_per_1k", "certain_per_1k",
                   "vader_compound", "vader_pos", "vader_neg"],
}

FEATURE_LABELS = {
    "n_tokens": "tokens", "n_sents": "sentences", "avg_sent_len": "sent. length",
    "ttr": "type-token ratio",
    "noun_pct": "noun %", "verb_pct": "verb %", "adj_pct": "adjective %",
    "adv_pct": "adverb %", "pron_pct": "pronoun %", "det_pct": "determiner %",
    "dep_dist": "dependency arc",
    "excl_per_1k": "exclamation /1k", "q_per_1k": "question /1k",
    "comma_per_1k": "comma /1k", "caps_per_1k": "ALL-CAPS /1k",
    "profanity_per_1k": "profanity /1k", "hedge_per_1k": "hedge /1k",
    "certain_per_1k": "certainty /1k",
    "vader_compound": "sentiment (compound)", "vader_pos": "sentiment (pos)",
    "vader_neg": "sentiment (neg)",
}

CHAIN_COLORS = {"cf": "#dc2626", "pm": "#f59e0b", "wf": "#2563eb"}
CHAIN_LABELS = {"cf": "CF (cross-family)", "pm": "PM (permuted)", "wf": "WF (within-family)"}
BENCH_LABELS = {"welfake": "WELFake", "gossipcop": "GossipCop", "ifnd": "IFND"}


# ---------------------------------------------------------------------------
# Load + drift computation
# ---------------------------------------------------------------------------


def _jaccard(a: str, b: str) -> float:
    A = set(str(a).split("|")) - {""}
    B = set(str(b).split("|")) - {""}
    if not A and not B:
        return np.nan
    return len(A & B) / len(A | B) if (A | B) else np.nan


def load_features() -> pd.DataFrame:
    df = pd.read_csv(FEAT / "features_v5.csv")
    df["content_lemmas"] = df["content_lemmas"].fillna("").astype(str)
    df["entities"] = df["entities"].fillna("").astype(str)
    return df


def compute_v0_vs_hf(df: pd.DataFrame) -> pd.DataFrame:
    """V0 condition rows: distance back to their HF lineage anchor.

    This is the V0-generation step (LLM writes an AI-fake article from the
    HF claim) -- the first transformation, before any laundering. Needed to
    anchor the full-pipeline trajectory on HF rather than on V0.
    """
    ref = df[df["condition"].isin(["HF", "V0"])]
    mu = ref[STYLE_FEATURES].mean().to_numpy()
    sd = ref[STYLE_FEATURES].std(ddof=0).replace(0, 1).to_numpy()

    def style_vec(row) -> np.ndarray:
        return (np.array([row[f] for f in STYLE_FEATURES], float) - mu) / sd

    hf = {}
    for _, r in df[df["condition"] == "HF"].iterrows():
        hf[(r["benchmark"], r["claim_id"])] = r

    records = []
    for _, row in df[df["condition"] == "V0"].iterrows():
        hf_row = hf.get((row["benchmark"], row["claim_id"]))
        if hf_row is None:
            continue
        sv = style_vec(row)
        records.append({
            "benchmark": row["benchmark"], "v0_source": row["v0_source"],
            "claim_id": row["claim_id"],
            "style_dist_hf": float(np.linalg.norm(sv - style_vec(hf_row))),
            "content_jac_hf": _jaccard(hf_row["content_lemmas"], row["content_lemmas"]),
            "ne_jac_hf": _jaccard(hf_row["entities"], row["entities"]),
        })
    return pd.DataFrame(records)


def compute_drift(df: pd.DataFrame) -> pd.DataFrame:
    """Per laundered doc: distances to its V0 and HF lineage anchors."""
    # z-score style space over the pooled HF + V0 reference distribution.
    ref = df[df["condition"].isin(["HF", "V0"])]
    mu = ref[STYLE_FEATURES].mean().to_numpy()
    sd = ref[STYLE_FEATURES].std(ddof=0).replace(0, 1).to_numpy()

    def style_vec(row) -> np.ndarray:
        return (np.array([row[f] for f in STYLE_FEATURES], float) - mu) / sd

    # Index V0 by (benchmark, v0_source, claim_id); HF by (benchmark, claim_id).
    v0 = {}
    for _, r in df[df["condition"] == "V0"].iterrows():
        v0[(r["benchmark"], r["v0_source"], r["claim_id"])] = r
    hf = {}
    for _, r in df[df["condition"] == "HF"].iterrows():
        hf[(r["benchmark"], r["claim_id"])] = r

    records = []
    laundered = df[df["condition"] == "L"]
    for _, row in laundered.iterrows():
        key_v0 = (row["benchmark"], row["v0_source"], row["claim_id"])
        key_hf = (row["benchmark"], row["claim_id"])
        v0_row = v0.get(key_v0)
        hf_row = hf.get(key_hf)
        if v0_row is None:
            continue
        sv = style_vec(row)
        rec = {
            "benchmark": row["benchmark"], "v0_source": row["v0_source"],
            "prompt": row["prompt"], "chain": row["chain"], "round": int(row["round"]),
            "claim_id": row["claim_id"],
            "style_dist_v0": float(np.linalg.norm(sv - style_vec(v0_row))),
            "content_jac_v0": _jaccard(v0_row["content_lemmas"], row["content_lemmas"]),
            "ne_jac_v0": _jaccard(v0_row["entities"], row["entities"]),
        }
        if hf_row is not None:
            rec["style_dist_hf"] = float(np.linalg.norm(sv - style_vec(hf_row)))
            rec["content_jac_hf"] = _jaccard(hf_row["content_lemmas"], row["content_lemmas"])
            rec["ne_jac_hf"] = _jaccard(hf_row["entities"], row["entities"])
        else:
            rec["style_dist_hf"] = np.nan
            rec["content_jac_hf"] = np.nan
            rec["ne_jac_hf"] = np.nan
        records.append(rec)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return "ns"


def table_T1(df: pd.DataFrame) -> pd.DataFrame:
    """Feature means per condition (pooled over benchmarks) + KS vs HF."""
    conds = [("HF", "HF", "none", 0), ("HR", "HR", "none", 0), ("V0", "V0", "none", 0)]
    for chain in ["cf", "pm", "wf"]:
        for rd in [1, 2, 3]:
            conds.append((f"{chain.upper()} R{rd}", "L", chain, rd))

    hf = df[df["condition"] == "HF"]
    rows = []
    for fam, feats in FEATURE_FAMILIES.items():
        for f in feats:
            row = {"family": fam, "feature": FEATURE_LABELS.get(f, f)}
            for label, cond, chain, rd in conds:
                if cond in ("HF", "HR", "V0"):
                    sub = df[df["condition"] == cond]
                else:
                    sub = df[(df["condition"] == "L") & (df["chain"] == chain) &
                             (df["round"] == rd) & (df["prompt"] == "v1_minimal")]
                if sub.empty:
                    row[f"{label}_mean"] = np.nan
                    continue
                row[f"{label}_mean"] = round(float(sub[f].mean()), 3)
                if cond != "HF" and not hf.empty:
                    _, p = ks_2samp(hf[f], sub[f])
                    row[f"{label}_ks"] = _stars(p)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "T1_feature_profile.csv", index=False)
    return out


def table_T2(drift: pd.DataFrame) -> pd.DataFrame:
    rows = []
    v1 = drift[drift["prompt"] == "v1_minimal"]
    for bench in sorted(v1["benchmark"].unique()):
        for chain in ["cf", "pm", "wf"]:
            for rd in [1, 2, 3]:
                sub = v1[(v1["benchmark"] == bench) & (v1["chain"] == chain) &
                         (v1["round"] == rd)]
                if sub.empty:
                    continue
                rows.append({
                    "benchmark": bench, "chain": chain, "round": rd, "n": len(sub),
                    "style_dist_v0": round(sub["style_dist_v0"].mean(), 3),
                    "content_jac_v0": round(sub["content_jac_v0"].mean(), 3),
                    "ne_jac_v0": round(sub["ne_jac_v0"].mean(), 3),
                    "style_dist_hf": round(sub["style_dist_hf"].mean(), 3),
                    "content_jac_hf": round(sub["content_jac_hf"].mean(), 3),
                })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "T2_drift_summary.csv", index=False)
    return out


def table_T3(df: pd.DataFrame) -> pd.DataFrame:
    """Features ranked by standardised shift HF -> CF R3."""
    pool = df[df["condition"].isin(["HF", "V0"])]
    hf = df[df["condition"] == "HF"]
    r3 = df[(df["condition"] == "L") & (df["chain"] == "cf") &
            (df["round"] == 3) & (df["prompt"] == "v1_minimal")]
    rows = []
    for f in ALL_FEATURES:
        sd = pool[f].std(ddof=0) or 1
        hf_mean = hf[f].mean()
        r3_mean = r3[f].mean()
        rows.append({
            "feature": FEATURE_LABELS.get(f, f),
            "HF_mean": round(hf_mean, 3),
            "CF_R3_mean": round(r3_mean, 3),
            "abs_delta": round(r3_mean - hf_mean, 3),
            "std_shift": round((r3_mean - hf_mean) / sd, 3),
        })
    out = pd.DataFrame(rows).sort_values("std_shift", key=lambda s: s.abs(),
                                         ascending=False).reset_index(drop=True)
    out.to_csv(TABLES / "T3_top_shifted_features.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_F1(drift: pd.DataFrame, v0hf: pd.DataFrame) -> None:
    """Cumulative drift from the human-fake (HF) source, per benchmark.

    All distances are anchored on HF. The trajectory is HF -> V0 -> R1 ->
    R2 -> R3: the HF->V0 segment (dashed grey) is the V0-generation step;
    V0->R1->R2->R3 (solid, per chain) is paraphrase laundering.

    Top row    : cumulative style distance from HF (z-space Euclidean).
    Bottom row : named-entity Jaccard with HF -- the factual scaffold.
    """
    v1 = drift[drift["prompt"] == "v1_minimal"]
    benches = sorted(v1["benchmark"].unique())
    fig, axes = plt.subplots(2, len(benches), figsize=(4.5 * len(benches), 7.2), sharex=True)
    if len(benches) == 1:
        axes = axes.reshape(2, 1)

    for col, bench in enumerate(benches):
        ax_s = axes[0, col]
        ax_c = axes[1, col]
        vh = v0hf[v0hf["benchmark"] == bench]
        v0_style = vh["style_dist_hf"].mean()
        v0_ne = vh["ne_jac_hf"].mean()
        # HF -> V0 generation step (shared across chains).
        ax_s.plot([0, 1], [0.0, v0_style], ls="--", lw=2.2, color="#9ca3af",
                  marker="o", ms=6, zorder=2)
        ax_c.plot([0, 1], [1.0, v0_ne], ls="--", lw=2.2, color="#9ca3af",
                  marker="o", ms=6, zorder=2)
        for chain in ["cf", "pm", "wf"]:
            ys_s = [v0_style]
            ys_c = [v0_ne]
            for rd in [1, 2, 3]:
                sub = v1[(v1["benchmark"] == bench) & (v1["chain"] == chain) &
                         (v1["round"] == rd)]
                ys_s.append(sub["style_dist_hf"].mean() if not sub.empty else np.nan)
                ys_c.append(sub["ne_jac_hf"].mean() if not sub.empty else np.nan)
            ax_s.plot([1, 2, 3, 4], ys_s, marker="o", lw=2.2, ms=7,
                      color=CHAIN_COLORS[chain], label=CHAIN_LABELS[chain], zorder=3)
            ax_c.plot([1, 2, 3, 4], ys_c, marker="o", lw=2.2, ms=7,
                      color=CHAIN_COLORS[chain], label=CHAIN_LABELS[chain], zorder=3)
        ax_s.axvspan(-0.15, 1, color="#f3f4f6", zorder=0)
        ax_c.axvspan(-0.15, 1, color="#f3f4f6", zorder=0)
        ax_s.set_title(BENCH_LABELS.get(bench, bench), fontsize=11, fontweight="bold")
        ax_s.set_ylim(bottom=0)
        ax_s.grid(axis="y", ls=":", alpha=0.4)
        ax_c.set_ylim(0, 1.05)
        ax_c.grid(axis="y", ls=":", alpha=0.4)
        ax_c.set_xticks([0, 1, 2, 3, 4])
        ax_c.set_xticklabels(["HF", "V0", "R1", "R2", "R3"])
        if col == 0:
            ax_s.set_ylabel("Style distance from HF\n(Euclidean, z-space)")
            ax_c.set_ylabel("Named-entity Jaccard\nwith HF")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Cumulative drift from the human-fake source  (HF → V0 → R1 → R2 → R3)",
                 fontsize=12, fontweight="bold", y=1.00)
    plt.tight_layout()
    plt.savefig(CHARTS / "F1_drift_trajectory.png", bbox_inches="tight")
    plt.close()


def fig_F2(df: pd.DataFrame) -> None:
    """Per-feature standardised shift vs HF, columns = conditions."""
    feats = [f for fam in FEATURE_FAMILIES.values() for f in fam]
    cond_specs = [("V0", "V0", None, 0)]
    for chain in ["cf", "pm", "wf"]:
        for rd in [1, 2, 3]:
            cond_specs.append((f"{chain.upper()} R{rd}", "L", chain, rd))
    cond_labels = [c[0] for c in cond_specs]

    pool = df[df["condition"].isin(["HF", "V0"])]
    hf = df[df["condition"] == "HF"]
    mat = np.full((len(feats), len(cond_specs)), np.nan)
    for i, f in enumerate(feats):
        sd = pool[f].std(ddof=0) or 1
        hf_mean = hf[f].mean()
        for j, (_, cond, chain, rd) in enumerate(cond_specs):
            if cond == "V0":
                sub = df[df["condition"] == "V0"]
            else:
                sub = df[(df["condition"] == "L") & (df["chain"] == chain) &
                         (df["round"] == rd) & (df["prompt"] == "v1_minimal")]
            if not sub.empty:
                mat[i, j] = (sub[f].mean() - hf_mean) / sd

    vmax = np.nanmax(np.abs(mat))
    fig, ax = plt.subplots(figsize=(8.5, 9))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cond_labels)))
    ax.set_xticklabels(cond_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([FEATURE_LABELS.get(f, f) for f in feats])
    for i in range(len(feats)):
        for j in range(len(cond_specs)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="black" if abs(v) < vmax * 0.6 else "white")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Std. shift from HF (σ)")
    ax.set_title("What changes: per-feature shift from human-fake baseline\n"
                 "(pooled over benchmarks, v1 prompt)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS / "F2_feature_heatmap.png", bbox_inches="tight")
    plt.close()


def fig_F3(drift: pd.DataFrame, v0hf: pd.DataFrame) -> None:
    """Decoupling, single panel, anchored on HF. Pooled over benchmarks and
    chains (v1 prompt); trajectory HF -> V0 -> R1 -> R2 -> R3.

    Left axis  : cumulative style distance from HF (rising).
    Right axis : Jaccard with HF for named entities (factual scaffold) and
                 content words (lexical turnover).
    The opposing trends are the style-attack signature.
    """
    v1 = drift[drift["prompt"] == "v1_minimal"]
    xs = [0, 1, 2, 3, 4]
    style = [0.0, v0hf["style_dist_hf"].mean()]
    ne = [1.0, v0hf["ne_jac_hf"].mean()]
    lex = [1.0, v0hf["content_jac_hf"].mean()]
    for rd in [1, 2, 3]:
        sub = v1[v1["round"] == rd]
        style.append(sub["style_dist_hf"].mean())
        ne.append(sub["ne_jac_hf"].mean())
        lex.append(sub["content_jac_hf"].mean())

    fig, ax1 = plt.subplots(figsize=(8.4, 5.4))
    c_style = "#7c3aed"
    ax1.axvspan(-0.15, 1, color="#f3f4f6", zorder=0)
    ax1.plot(xs, style, marker="o", lw=2.6, ms=9, color=c_style,
             label="style distance from HF")
    ax1.set_xlabel("Pipeline stage")
    ax1.set_ylabel("Cumulative style distance from HF  (Euclidean, z-space)",
                   color=c_style)
    ax1.tick_params(axis="y", labelcolor=c_style)
    ax1.set_ylim(bottom=0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["HF", "V0", "R1", "R2", "R3"])
    ax1.grid(axis="y", ls=":", alpha=0.35)
    ax1.text(0.5, ax1.get_ylim()[1] * 0.05, "generation", ha="center",
             fontsize=8, style="italic", color="#6b7280")
    ax1.text(3.0, ax1.get_ylim()[1] * 0.05, "laundering", ha="center",
             fontsize=8, style="italic", color="#6b7280")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xs, ne, marker="s", lw=2.6, ms=8, color="#0891b2",
             label="named-entity Jaccard (factual scaffold)")
    ax2.plot(xs, lex, marker="v", lw=2.6, ms=8, color="#16a34a",
             label="content-word Jaccard (lexical turnover)")
    ax2.set_ylabel("Jaccard with HF", color="#0f766e")
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(axis="y", labelcolor="#0f766e")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=True, framealpha=0.9, edgecolor="none",
               fontsize=8.8, loc="center right")
    ax1.set_title("Anchored on HF: the V0-generation step rewrites style and\n"
                  "vocabulary; laundering then adds further style drift",
                  fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS / "F3_style_content_scatter.png", bbox_inches="tight")
    plt.close()


def fig_F4(df: pd.DataFrame) -> None:
    """Violin distributions of key features across HF / V0 / CF R1-R3."""
    key_feats = ["avg_sent_len", "ttr", "hedge_per_1k", "certain_per_1k",
                 "adj_pct", "vader_compound"]
    cond_specs = [("HF", "HF", None, 0), ("V0", "V0", None, 0)]
    for rd in [1, 2, 3]:
        cond_specs.append((f"CF R{rd}", "L", "cf", rd))
    cond_labels = [c[0] for c in cond_specs]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, f in zip(axes.flat, key_feats):
        data = []
        for _, cond, chain, rd in cond_specs:
            if cond in ("HF", "V0"):
                sub = df[df["condition"] == cond]
            else:
                sub = df[(df["condition"] == "L") & (df["chain"] == chain) &
                         (df["round"] == rd) & (df["prompt"] == "v1_minimal")]
            data.append(sub[f].dropna().to_numpy())
        parts = ax.violinplot(data, showmeans=True, showextrema=False)
        for k, pc in enumerate(parts["bodies"]):
            shade = "#9ca3af" if k < 2 else CHAIN_COLORS["cf"]
            pc.set_facecolor(shade)
            pc.set_alpha(0.65)
        parts["cmeans"].set_color("black")
        ax.set_xticks(range(1, len(cond_labels) + 1))
        ax.set_xticklabels(cond_labels, fontsize=8)
        ax.set_title(FEATURE_LABELS.get(f, f), fontsize=10, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.4)
    fig.suptitle("Feature distributions shift along the CF laundering chain",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS / "F4_feature_distributions.png", bbox_inches="tight")
    plt.close()


def fig_F5(drift: pd.DataFrame, v0hf: pd.DataFrame) -> None:
    """v1 vs v2 prompt ablation on the CF chain, anchored on HF.

    Trajectory HF -> V0 -> R1 -> R2 -> R3. The HF->V0 generation step is
    shared (V0 does not depend on the laundering prompt); v1 and v2 diverge
    only over the laundering rounds.
    """
    cf = drift[drift["chain"] == "cf"]
    v0_style = v0hf["style_dist_hf"].mean()
    v0_content = v0hf["content_jac_hf"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, metric, v0val, title, ylab in (
        (axes[0], "style_dist_hf", v0_style,
         "Cumulative style distance from HF", "Euclidean (z-space)"),
        (axes[1], "content_jac_hf", v0_content,
         "Content-word Jaccard with HF", "content-word Jaccard"),
    ):
        # HF -> V0 generation step (shared).
        ax.plot([0, 1], [0.0 if metric.startswith("style") else 1.0, v0val],
                ls="--", lw=2.3, color="#9ca3af", marker="o", ms=6, zorder=2)
        for prompt, color, lab in (("v1_minimal", "#2563eb", "v1 (minimal)"),
                                   ("v2_preservation", "#dc2626", "v2 (preservation)")):
            ys = [v0val]
            for rd in [1, 2, 3]:
                sub = cf[(cf["prompt"] == prompt) & (cf["round"] == rd)]
                ys.append(sub[metric].mean() if not sub.empty else np.nan)
            ax.plot([1, 2, 3, 4], ys, marker="o", lw=2.3, ms=7,
                    color=color, label=lab, zorder=3)
        ax.axvspan(-0.15, 1, color="#f3f4f6", zorder=0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xticklabels(["HF", "V0", "R1", "R2", "R3"])
        ax.grid(axis="y", ls=":", alpha=0.4)
        if metric.startswith("content"):
            ax.set_ylim(0, 1.05)
        else:
            ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Prompt ablation: v1-minimal vs v2-preservation on the CF chain",
                 fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(CHARTS / "F5_prompt_ablation.png", bbox_inches="tight")
    plt.close()


def fig_F6(drift: pd.DataFrame) -> None:
    """Per-chain cumulative drift from HF at the deepest round (R3).

    Bars are cumulative HF -> R3 values (they include the HF->V0 generation
    step plus three laundering rounds), so they show total transformation
    from the human-fake source.
    """
    v1r3 = drift[(drift["prompt"] == "v1_minimal") & (drift["round"] == 3)]
    chains = ["cf", "pm", "wf"]
    style = [v1r3[v1r3["chain"] == c]["style_dist_hf"].mean() for c in chains]
    content = [v1r3[v1r3["chain"] == c]["content_jac_hf"].mean() for c in chains]
    ne = [v1r3[v1r3["chain"] == c]["ne_jac_hf"].mean() for c in chains]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(chains))
    ax1.bar(x, style, color=[CHAIN_COLORS[c] for c in chains], edgecolor="black", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([CHAIN_LABELS[c] for c in chains], fontsize=8.5)
    ax1.set_ylabel("Style distance from HF (z-space)")
    ax1.set_title("Cumulative style drift from HF at R3", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.4)
    for i, v in enumerate(style):
        ax1.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    w = 0.38
    ax2.bar(x - w / 2, content, w, label="content-word Jaccard",
            color="#16a34a", edgecolor="black", lw=0.6)
    ax2.bar(x + w / 2, ne, w, label="named-entity Jaccard",
            color="#0891b2", edgecolor="black", lw=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels([CHAIN_LABELS[c] for c in chains], fontsize=8.5)
    ax2.set_ylabel("Jaccard with HF")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Content retention vs HF at R3", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", ls=":", alpha=0.4)
    fig.suptitle("Chain comparison at the deepest round (R3), anchored on HF",
                 fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(CHARTS / "F6_chain_comparison.png", bbox_inches="tight")
    plt.close()


def fig_F7(drift: pd.DataFrame, v0hf: pd.DataFrame) -> None:
    """Full-pipeline trajectory anchored on the human-fake (HF) source.

    The complete journey HF -> V0 -> R1 -> R2 -> R3:
      HF -> V0   : the V0-generation step (LLM writes an AI-fake article
                   from the HF claim). Drawn dashed grey -- this is NOT
                   laundering, it is the upstream generation.
      V0 -> R1..3: paraphrase laundering, per chain.

    Left  : cumulative style distance from HF (z-space Euclidean).
    Right  : named-entity + content-word Jaccard with HF.
    Shows that most of the surface change is already present at V0, and
    laundering then pushes style further while entities decay slowly.
    """
    v1 = drift[drift["prompt"] == "v1_minimal"]
    v0_style = v0hf["style_dist_hf"].mean()
    v0_ne = v0hf["ne_jac_hf"].mean()
    v0_lex = v0hf["content_jac_hf"].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    xs_full = [0, 1, 2, 3, 4]
    xlabels = ["HF\n(source)", "V0\n(AI-fake)", "R1", "R2", "R3"]

    # ---- Panel A: style distance from HF ----
    ax1.plot([0, 1], [0.0, v0_style], ls="--", lw=2.6, color="#6b7280",
             marker="o", ms=9, zorder=2)
    for chain in ["cf", "pm", "wf"]:
        ys = [v0_style]
        for rd in [1, 2, 3]:
            sub = v1[(v1["chain"] == chain) & (v1["round"] == rd)]
            ys.append(sub["style_dist_hf"].mean() if not sub.empty else np.nan)
        ax1.plot([1, 2, 3, 4], ys, marker="o", lw=2.6, ms=8,
                 color=CHAIN_COLORS[chain], label=CHAIN_LABELS[chain], zorder=3)
    ax1.axvspan(-0.15, 1, color="#f3f4f6", zorder=0)
    ax1.text(0.5, ax1.get_ylim()[1] * 0.06, "generation", ha="center",
             fontsize=8, style="italic", color="#6b7280")
    ax1.text(2.5, ax1.get_ylim()[1] * 0.06, "laundering", ha="center",
             fontsize=8, style="italic", color="#6b7280")
    ax1.set_xticks(xs_full)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("Cumulative style distance from HF\n(Euclidean, z-space)")
    ax1.set_ylim(bottom=0)
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax1.set_title("Style: most surface change lands at V0;\nlaundering then pushes further",
                  fontsize=10.5, fontweight="bold")

    # ---- Panel B: Jaccard with HF ----
    for metric, v0val, color, marker, lab in (
        ("ne_jac_hf", v0_ne, "#0891b2", "s", "named-entity Jaccard"),
        ("content_jac_hf", v0_lex, "#16a34a", "v", "content-word Jaccard"),
    ):
        ax2.plot([0, 1], [1.0, v0val], ls="--", lw=2.6, color="#9ca3af",
                 marker=marker, ms=8, zorder=2)
        for chain in ["cf", "pm", "wf"]:
            ys = [v0val]
            for rd in [1, 2, 3]:
                sub = v1[(v1["chain"] == chain) & (v1["round"] == rd)]
                ys.append(sub[metric].mean() if not sub.empty else np.nan)
            ax2.plot([1, 2, 3, 4], ys, marker=marker, lw=2.0, ms=6,
                     color=color, alpha=0.5 + 0.5 * (chain == "cf"), zorder=3)
        # Solid reference line: CF chain, labelled.
        ax2.plot([], [], marker=marker, color=color, lw=2.4, label=lab)
    ax2.axvspan(-0.15, 1, color="#f3f4f6", zorder=0)
    ax2.set_xticks(xs_full)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("Jaccard with HF source")
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", ls=":", alpha=0.4)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax2.set_title("Content vs HF: entities and wording are both\nlargely replaced at the V0-generation step",
                  fontsize=10.5, fontweight="bold")

    fig.suptitle("Full pipeline from the human-fake source: HF → V0 → R1 → R2 → R3"
                 "  (pooled, v1 prompt; one line per chain)",
                 fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(CHARTS / "F7_pipeline_from_HF.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    feat_path = FEAT / "features_v5.csv"
    if not feat_path.exists():
        print(f"ERROR: {feat_path} not found. Run 81_linguistic_features.py first.",
              file=sys.stderr)
        return 1

    df = load_features()
    print(f"Loaded {len(df)} feature rows.")
    print(f"  conditions: {dict(df['condition'].value_counts())}")

    drift = compute_drift(df)
    drift.to_csv(FEAT / "drift_v5.csv", index=False)
    print(f"Computed drift for {len(drift)} laundered docs -> drift_v5.csv")

    v0hf = compute_v0_vs_hf(df)
    print(f"Computed V0-vs-HF generation step for {len(v0hf)} V0 docs")

    print("\nTables:")
    table_T1(df); print("  T1_feature_profile.csv")
    table_T2(drift); print("  T2_drift_summary.csv")
    t3 = table_T3(df); print("  T3_top_shifted_features.csv")

    print("\nFigures:")
    fig_F1(drift, v0hf); print("  F1_drift_trajectory.png")
    fig_F2(df); print("  F2_feature_heatmap.png")
    fig_F3(drift, v0hf); print("  F3_style_content_scatter.png")
    fig_F4(df); print("  F4_feature_distributions.png")
    fig_F5(drift, v0hf); print("  F5_prompt_ablation.png")
    fig_F6(drift); print("  F6_chain_comparison.png")
    fig_F7(drift, v0hf); print("  F7_pipeline_from_HF.png")

    print("\nTop 8 most-shifted features (HF -> CF R3):")
    for _, r in t3.head(8).iterrows():
        print(f"  {r['feature']:24s} {r['std_shift']:+.2f} σ   "
              f"(HF {r['HF_mean']} -> CF R3 {r['CF_R3_mean']})")

    print(f"\nFigures written to: {CHARTS}")
    print(f"Tables written to:  {TABLES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
