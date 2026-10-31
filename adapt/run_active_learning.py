"""IMPL-P4.2: rounds of select -> "label" -> adapt -> re-score -> results/active_learning.csv.

This simulates annotation: "labelling" reveals a transcript the manifest already has.
Each round retrains from the P2.2 adapters on the cumulative labelled set, so
"budget" means the same as in the sweep. Resume-safe: a finished round is reloaded
from its run directory. CLI: python -m adapt.run_active_learning
"""
import argparse
import os
from typing import Dict, Iterable, Optional

import pandas as pd

from asr_utils import build_decoder, load_json, mean_frame_entropy
from adapt.base10 import load_final
from adapt.paths import Paths, get_paths
from adapt.run_budget_sweep import append_row
from adapt.selection_scores import STRATEGIES, entropy_from_cache, fit_clusters, select
from adapt.train_on_cache import Adaptation, FeatureStore, RunSpec, budget_subset, run_one
from scripts.build_audio_index import load_index
from scripts.cache_features import assert_gate_passed
from scripts.make_heldout_split import split_views


def rescore(model, store: FeatureStore, spec: RunSpec, remaining: pd.DataFrame, protocol: dict,
            pretrain: str, runs_root: str) -> Dict[str, float]:
    """Entropy of the remaining pool under the adapter saved for this round."""
    import torch
    ad = Adaptation(model, spec.method, {**protocol, "_pretrain_dir": os.path.dirname(pretrain)}, pretrain)
    try:
        ad.load_weights(torch.load(os.path.join(runs_root, spec.name, "adapter.pt"), map_location="cpu", weights_only=True))
        logits = ad.logits(store, remaining, protocol["batch_size"])
    finally:
        ad.close()
    return {c: mean_frame_entropy(lg) for c, lg in zip(remaining["clip_id"], logits)}


def run(paths: Paths, strategies: Iterable[str] = ("S0", "S1", "S2", "S3"), dialects: Optional[Iterable[str]] = None,
        model=None, processor=None, decoder=None) -> pd.DataFrame:
    protocol, held = load_json(paths.protocol_json), load_json(paths.heldout_json)
    assert_gate_passed(paths.gate_json, paths.base10_final)
    assert all(s in STRATEGIES for s in strategies)
    method = protocol["al_method"]
    views = split_views(load_index(paths.audio_index), held["base10_regions"], held["heldout_regions"])
    if model is None:
        model, processor = load_final(paths.base10_final)
        decoder = build_decoder(processor.tokenizer, paths.arpa, protocol["lm_alpha"], protocol["lm_beta"])
    pretrain = os.path.join(paths.pretrain_dir, "adapters.pt")
    done = set()
    if os.path.exists(paths.active_learning):
        df = pd.read_csv(paths.active_learning)
        done = {tuple(r) for r in df[["strategy", "dialect", "cumulative_minutes", "seed"]].itertuples(index=False)}

    store = FeatureStore(paths.features)
    for dialect in dialects or held["heldout_regions"]:
        store.clear()
        pick = lambda name: views[name][views[name]["region"] == dialect].reset_index(drop=True)
        pool, valid, test = pick("heldout_pool"), pick("heldout_valid"), pick("heldout_test")
        clusters = fit_clusters(pool, paths.features, protocol["kmeans_k"])
        clusters_f0 = fit_clusters(pool, paths.features, protocol["kmeans_k"], f0_root=paths.f0) if "S4" in strategies else None
        for strategy in strategies:
            for seed in protocol["seeds"]:
                labelled, cumulative = [], 0.0
                entropy = entropy_from_cache(paths.features, pool["clip_id"].tolist())  # round 0: zero-shot model
                for round_no, minutes in enumerate(protocol["al_round_minutes"]):
                    cumulative += minutes
                    spec = RunSpec(method, dialect, float(cumulative), int(seed), strategy)
                    run_dir = os.path.join(paths.runs, spec.name)
                    key = (strategy, dialect, float(cumulative), int(seed))
                    if key in done:
                        labelled = pd.read_csv(os.path.join(run_dir, "selected_clips.csv"))["clip_id"].tolist()
                    else:
                        if strategy == "S0":
                            # Same subsets as the budget sweep, so S0 is that sweep's M3 row
                            # and shares its run directory instead of training it twice.
                            train_df = budget_subset(pool, cumulative, seed)
                        else:
                            remaining = pool[~pool["clip_id"].isin(labelled)]
                            labelled += select(strategy, remaining, minutes, seed + int(cumulative), entropy,
                                               clusters_f0 if strategy == "S4" else clusters)
                            train_df = pool[pool["clip_id"].isin(labelled)].reset_index(drop=True)
                        labelled = train_df["clip_id"].tolist()
                        if strategy == "S0" and os.path.exists(os.path.join(run_dir, "metrics.json")):
                            row = {**load_json(os.path.join(run_dir, "metrics.json")),
                                   **load_json(os.path.join(run_dir, "run_config.json"))["train"],
                                   "train_minutes": train_df["duration_s"].sum() / 60, "seconds": 0.0}
                        else:
                            row = run_one(model, processor, decoder, store, spec, train_df, valid, test, protocol,
                                          pretrain, paths.base10_final, paths.runs)
                        append_row(paths.active_learning, {
                            "strategy": strategy, "dialect": dialect, "round": round_no,
                            "cumulative_minutes": float(cumulative), "seed": int(seed), "wer": row["wer"], "cer": row["cer"],
                            "wer_greedy": row["wer_greedy"], "best_valid_wer": row["best_valid_wer"], "updates": row["updates"],
                            "n_labelled": len(train_df), "labelled_minutes": row["train_minutes"], "method": method})
                        print(f"{spec.name}: WER {row['wer']:.4f}, {row['updates']} updates, {row['seconds']:.0f} s")
                    if strategy in ("S1", "S3", "S4"):
                        remaining = pool[~pool["clip_id"].isin(labelled)].reset_index(drop=True)
                        entropy = rescore(model, store, spec, remaining, protocol, pretrain, paths.runs)
    return pd.read_csv(paths.active_learning)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["S0", "S1", "S2", "S3"])
    ap.add_argument("--dialects", nargs="+", default=None)
    args = ap.parse_args()
    run(get_paths(False), args.strategies, args.dialects)
