"""IMPL-P1.2: the held-out split and the frozen adaptation protocol.

Four views of the corpus, all derived from cache/audio/index.csv:
  base-10 train/valid/test  the 10 base dialects' own splits
  held-out pool             held-out dialects' train split (the labelling budget)
  held-out valid            held-out dialects' validation split: every early stop
                            and tuning decision in Phases 3, 4 and 6
  held-out test             held-out dialects' test split: final reporting only
"""
import torch  # noqa: F401  (must load before pandas on Windows, or c10.dll fails: WinError 1114)
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from asr_utils import REGIONS, save_json  # noqa: E402

HELDOUT_REGIONS = ["Chittagong", "Rangpur"]

# The one fixed training rule (F.0 tier 2): same for every method, budget and seed.
PROTOCOL = {
    "patience_evals": 3,
    "eval_every_updates": 50,
    "max_updates": 2000,
    "early_stop_metric": "held-out valid greedy WER",
    "batch_size": 8,
    "budgets_minutes": [15, 30, 60, 120],
    "m4_budgets_minutes": [60, 120],
    "seeds": [0, 1, 2],
    "grad_clip": 1.0,
    # Tunables (F.0 tier 3): tune once on held-out valid, then freeze here.
    "lr": {"M1": 0.01, "M2": 0.001, "M3": 0.001, "M4": 0.00001},
    "adapter_layers": [16, 17, 18, 19, 20, 21, 22, 23],
    "bottleneck": 64,
    "d_emb": 32,
    "beam_width": 100,
    "lm_alpha": 0.5,
    "lm_beta": 1.5,
    "kmeans_k": 8,
    "al_round_minutes": [15, 15, 30, 60],
    "al_method": "M3",
    # IMPL-P2.2 pre-training: its own eval cadence, since valid needs a full forward pass.
    "pretrain_eval_every_updates": 200,
    "pretrain_max_updates": 4000,
    "pretrain_valid_clips": 400,
    "pretrain_lr": 0.001,
    "pretrain_batch_size": 4,
    "pretrain_temperature": 0.5,
}


def run(index: pd.DataFrame, heldout_json: str, protocol_json: str, protocol_overrides=None) -> dict:
    regions = sorted(index["region"].unique())
    assert set(regions) == set(REGIONS), f"expected the 12 corpus regions, got {regions}"
    assert all(r in regions for r in HELDOUT_REGIONS)
    base10 = [r for r in regions if r not in HELDOUT_REGIONS]
    assert len(base10) == 10
    save_json({"heldout_regions": HELDOUT_REGIONS, "base10_regions": base10, "seed": 42,
               "note": "views: see scripts/make_heldout_split.py; held-out test is for final reporting only"},
              heldout_json)
    if not os.path.exists(protocol_json):  # tuned values live in this file; never overwrite them
        save_json({**PROTOCOL, **(protocol_overrides or {})}, protocol_json)

    views = split_views(index, base10, HELDOUT_REGIONS)
    for name, df in views.items():
        print(f"{name:14s} {len(df):6d} clips  {df['duration_s'].sum() / 3600:6.2f} h")

    base_chars = set("".join(views["base10_train"]["normalized"]))
    pool_text = "".join(views["heldout_pool"]["normalized"])
    missing = {c for c in set(pool_text) if c not in base_chars and c != " "}
    n_missing = sum(pool_text.count(c) for c in missing)
    print(f"held-out characters absent from the base-10 vocab: {sorted(missing)} "
          f"({n_missing} of {len(pool_text)} characters)")
    return {"base10": base10, "heldout": HELDOUT_REGIONS, "views": views}


def split_views(index: pd.DataFrame, base10, heldout) -> dict:
    is_base = index["region"].isin(base10)
    is_held = index["region"].isin(heldout)
    return {
        "base10_train": index[is_base & (index["split"] == "train")].reset_index(drop=True),
        "base10_valid": index[is_base & (index["split"] == "validation")].reset_index(drop=True),
        "base10_test": index[is_base & (index["split"] == "test")].reset_index(drop=True),
        "heldout_pool": index[is_held & (index["split"] == "train")].reset_index(drop=True),
        "heldout_valid": index[is_held & (index["split"] == "validation")].reset_index(drop=True),
        "heldout_test": index[is_held & (index["split"] == "test")].reset_index(drop=True),
    }
