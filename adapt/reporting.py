"""IMPL-P3.3, P4.3, P5.1: figures and tables. Everything reads files in results/ and
adapt/runs/, nothing here touches a model. The CIs are paired over test utterances:
one resample of utterances is applied to every seed of a cell."""
import glob
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from asr_utils import bootstrap_ci, compute_wer_cer

# Fixed order: a method keeps its colour wherever it appears.
SERIES_COLOURS = {"M1": "#2a78d6", "M2": "#eb6834", "M3": "#1baf7a", "M4": "#eda100",
                  "S0": "#2a78d6", "S1": "#eb6834", "S2": "#1baf7a", "S3": "#eda100", "S4": "#e87ba4"}
LABELS = {"M1": "M1 embedding row (oracle)", "M2": "M2 fresh adapters", "M3": "M3 SD-FiLM (oracle)",
          "M4": "M4 top-layer fine-tune", "S0": "S0 random", "S1": "S1 entropy", "S2": "S2 diversity",
          "S3": "S3 hybrid", "S4": "S4 hybrid + F0"}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"


def reference_lines(m0_csv: str, upper_csv: str) -> pd.DataFrame:
    """Zero-shot (M0) and all-12 upper-bound WER per held-out dialect, same test clips."""
    m0 = pd.read_csv(m0_csv).fillna("")
    upper = pd.read_csv(upper_csv).fillna("")
    rows = []
    for dialect, g in m0.groupby("region"):
        u = upper[upper["region"] == dialect]
        rows.append({"dialect": dialect, "zero_shot": compute_wer_cer(g["reference"].tolist(), g["hypothesis"].tolist())["wer"],
                     "upper_bound": compute_wer_cer(u["reference"].tolist(), u["hypothesis"].tolist())["wer"]})
    return pd.DataFrame(rows)


def _cell_ci(run_dirs: List[str]) -> Optional[tuple]:
    """Corpus WER with a 95 % CI, from per-utterance edits, pooled over a cell's seeds."""
    frames = [pd.read_csv(os.path.join(d, "predictions.csv")) for d in run_dirs if os.path.exists(os.path.join(d, "predictions.csv"))]
    if not frames:
        return None
    df = pd.concat(frames)
    return bootstrap_ci(df["n_edits"].to_numpy(), weights=df["n_ref_words"].to_numpy())


def curve_table(results: pd.DataFrame, group: str, runs_root: str, x: str) -> pd.DataFrame:
    """One row per (group, dialect, budget): mean WER over seeds, CI, seed count."""
    rows = []
    for (key, dialect, budget), g in results.groupby([group, "dialect", x]):
        dirs = []
        for r in g.itertuples():
            method = getattr(r, "method", "M3")
            strategy = getattr(r, "strategy", "S0")
            suffix = "" if strategy == "S0" else f"_{strategy}"
            dirs.append(os.path.join(runs_root, f"{method}_{dialect}_{budget:g}min_{r.seed}{suffix}"))
        ci = _cell_ci(dirs)
        rows.append({group: key, "dialect": dialect, "minutes": budget, "wer": g["wer"].mean(), "seeds": len(g),
                     "ci_lo": ci[1] if ci else np.nan, "ci_hi": ci[2] if ci else np.nan})
    return pd.DataFrame(rows)


def plot_curves(table: pd.DataFrame, group: str, refs: pd.DataFrame, out_path: str, title: str) -> None:
    dialects = sorted(table["dialect"].unique())
    fig, axes = plt.subplots(1, len(dialects), figsize=(5.6 * len(dialects), 4.2), sharey=True, squeeze=False,
                             facecolor=SURFACE)
    for ax, dialect in zip(axes[0], dialects):
        ax.set_facecolor(SURFACE)
        for key, g in table[table["dialect"] == dialect].groupby(group):
            g = g.sort_values("minutes")
            colour = SERIES_COLOURS[key]
            short = g["seeds"].min() < 3
            ax.fill_between(g["minutes"], g["ci_lo"], g["ci_hi"], color=colour, alpha=0.14, linewidth=0)
            ax.plot(g["minutes"], g["wer"], color=colour, linewidth=2, marker="o", markersize=5,
                    linestyle="--" if short else "-", label=LABELS[key] + (" (<3 seeds)" if short else ""))
        ref = refs[refs["dialect"] == dialect]
        if len(ref):
            ax.axhline(ref["zero_shot"].iloc[0], color=MUTED, linewidth=1.2, linestyle=":", label="M0 zero-shot")
            ax.axhline(ref["upper_bound"].iloc[0], color=INK, linewidth=1.2, linestyle="--", label="All-12 upper bound")
        ax.set_title(dialect, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Labelled minutes", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0][0].set_ylabel("Test WER (lower is better)", color=MUTED)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def minutes_to_target(table: pd.DataFrame, group: str, refs: pd.DataFrame) -> pd.DataFrame:
    """Minutes to reach the midpoint of zero-shot and upper bound, interpolating
    between measured budgets. Never extrapolates past the largest budget."""
    rows = []
    for (key, dialect), g in table.groupby([group, "dialect"]):
        ref = refs[refs["dialect"] == dialect]
        if ref.empty:
            continue
        zero, upper = ref["zero_shot"].iloc[0], ref["upper_bound"].iloc[0]
        target = (zero + upper) / 2
        xs = [0.0] + g.sort_values("minutes")["minutes"].tolist()
        ys = [zero] + g.sort_values("minutes")["wer"].tolist()
        reached = None
        for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
            if y1 <= target < y0:
                reached = x0 + (y0 - target) / (y0 - y1) * (x1 - x0)
                break
        rows.append({group: key, "dialect": dialect, "target_wer": target,
                     "minutes_to_target": reached if reached is not None else f"not reached within {xs[-1]:g} min"})
    return pd.DataFrame(rows)


def sdi_table(runs_root: str, out_csv: Optional[str] = None) -> pd.DataFrame:
    """S/D/I as a share of reference words, for every saved run."""
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_root, "*", "predictions.csv"))):
        df = pd.read_csv(path)
        n = df["n_ref_words"].sum()
        rows.append({"run": os.path.basename(os.path.dirname(path)), "substitutions_pct": 100 * df["substitutions"].sum() / n,
                     "deletions_pct": 100 * df["deletions"].sum() / n, "insertions_pct": 100 * df["insertions"].sum() / n,
                     "wer": df["n_edits"].sum() / n})
    table = pd.DataFrame(rows)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        table.to_csv(out_csv, index=False)
    return table
