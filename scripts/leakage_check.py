"""IMPL-P0.2: how much do transcripts repeat across splits? (Part C check #1)

There is no speaker column, so repeated text is the available proxy for the same
recording or session appearing in two splits. Comparisons stay within a region,
which keeps the full train-vs-test comparison cheap enough to not need sampling.
"""
import torch  # noqa: F401  (must load before pandas on Windows, or c10.dll fails: WinError 1114)
import argparse
import os
import sys
from collections import Counter

import pandas as pd
from rapidfuzz import fuzz, process

sys.path.insert(0, os.path.abspath("."))
from asr_utils import load_manifest, normalize_bengali  # noqa: E402

SPLIT_PAIRS = [("train", "validation"), ("train", "test"), ("validation", "test")]


def run(data_root: str, out_path: str, threshold: float = 90.0, max_rows_per_region=None) -> pd.DataFrame:
    frames = {s: load_manifest(data_root, s) for s in ("train", "validation", "test")}
    for df in frames.values():
        df["norm"] = df["text"].map(normalize_bengali)
    if max_rows_per_region:
        frames = {s: df.groupby("region").head(max_rows_per_region) for s, df in frames.items()}

    rows, examples = [], []
    for a, b in SPLIT_PAIRS:
        for region in sorted(frames[a]["region"].unique()):
            left = frames[a][frames[a]["region"] == region]
            right = frames[b][frames[b]["region"] == region]
            exact = right["norm"].isin(set(left["norm"]))
            scores = process.cdist(right["norm"].tolist(), left["norm"].tolist(), scorer=fuzz.ratio,
                                   score_cutoff=threshold, workers=-1, dtype="float32")
            near_mask = scores.max(axis=1) >= threshold
            rows.append({"pair": f"{a} vs {b}", "region": region, "n_right": len(right),
                         "exact_dup": int(exact.sum()), "near_dup": int(near_mask.sum())})
            if len(examples) < 10:
                for i in near_mask.nonzero()[0][:1]:
                    j = scores[i].argmax()
                    examples.append((f"{a} vs {b} / {region}", float(scores[i, j]),
                                     left["norm"].iloc[j][:90], right["norm"].iloc[i][:90]))
    table = pd.DataFrame(rows)

    def token_set(df):
        return [set(t.split()) for t in df["norm"]]
    doc_freq = Counter(tok for df in frames.values() for s in token_set(df) for tok in s)
    rare = {t for t, n in doc_freq.items() if n <= 3}
    train_rare = {t for s in token_set(frames["train"]) for t in s} & rare
    test_rare = {t for s in token_set(frames["test"]) for t in s} & rare
    shared = sorted(train_rare & test_rare)

    summary = table.groupby("pair")[["n_right", "exact_dup", "near_dup"]].sum()
    summary["near_dup_pct"] = (100 * summary["near_dup"] / summary["n_right"]).round(2)
    by_region = table[table["pair"] == "train vs test"].copy()
    by_region["near_dup_pct"] = (100 * by_region["near_dup"] / by_region["n_right"]).round(2)

    lines = ["# Transcript leakage report (IMPL-P0.2)", "",
             f"Near-duplicate = `rapidfuzz.fuzz.ratio >= {threshold:g}` on normalized text, within a region. "
             "Counts are clips of the right-hand split that have a match in the left-hand split.", "",
             "## Per split pair", "", summary.to_markdown(), "",
             "## Train vs test, per region", "",
             by_region.drop(columns="pair").to_markdown(index=False), "",
             f"## Rare tokens (appear in at most 3 transcripts)", "",
             f"{len(rare)} rare tokens overall; {len(shared)} occur in both train and test.", "",
             "## Example near-duplicate pairs", ""]
    for where, score, l, r in examples:
        lines += [f"- {where} (score {score:.0f})", f"  - left: {l}", f"  - right: {r}"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(summary.to_string())
    print(f"rare tokens shared by train and test: {len(shared)}")
    print(f"Wrote {out_path}")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./models")
    ap.add_argument("--out", default="reports/leakage_report.md")
    args = ap.parse_args()
    run(args.data_root, args.out)
