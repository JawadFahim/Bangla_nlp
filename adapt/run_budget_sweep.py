"""IMPL-P3.2: methods x dialects x budgets x seeds -> results/learning_curves.csv.

Resume-safe: a finished row is skipped, so it can be stopped and restarted at any
time. CLI, preferred for long runs because it survives a notebook kernel restart:
    python -m adapt.run_budget_sweep
"""
import argparse
import os
from typing import Iterable, Optional

import pandas as pd

from asr_utils import build_decoder, load_json
from adapt.base10 import load_final
from adapt.paths import Paths, get_paths
from adapt.train_on_cache import FeatureStore, RunSpec, budget_subset, run_one
from scripts.build_audio_index import load_index
from scripts.cache_features import assert_gate_passed
from scripts.make_heldout_split import split_views


def done_keys(csv_path: str, columns=("method", "dialect", "budget_minutes", "seed", "strategy")) -> set:
    if not os.path.exists(csv_path):
        return set()
    df = pd.read_csv(csv_path)
    return {tuple(r) for r in df[list(columns)].itertuples(index=False)}


def append_row(csv_path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)


def plan(protocol: dict, methods: Iterable[str], dialects: Iterable[str]):
    for dialect in dialects:
        for method in methods:
            budgets = protocol["m4_budgets_minutes"] if method == "M4" else protocol["budgets_minutes"]
            for budget in budgets:
                for seed in protocol["seeds"]:
                    yield RunSpec(method, dialect, float(budget), int(seed))


def run(paths: Paths, methods=("M1", "M2", "M3", "M4"), dialects: Optional[Iterable[str]] = None, model=None,
        processor=None, decoder=None, limit: Optional[int] = None) -> pd.DataFrame:
    protocol, held = load_json(paths.protocol_json), load_json(paths.heldout_json)
    assert_gate_passed(paths.gate_json, paths.base10_final)
    dialects = list(dialects or held["heldout_regions"])
    views = split_views(load_index(paths.audio_index), held["base10_regions"], held["heldout_regions"])
    if model is None:
        model, processor = load_final(paths.base10_final)
        decoder = build_decoder(processor.tokenizer, paths.arpa, protocol["lm_alpha"], protocol["lm_beta"])
    pretrain = os.path.join(paths.pretrain_dir, "adapters.pt")
    finished = done_keys(paths.learning_curves)
    todo = [s for s in plan(protocol, methods, dialects)
            if (s.method, s.dialect, s.budget_minutes, s.seed, s.strategy) not in finished]
    todo = todo[:limit] if limit else todo
    print(f"{len(finished)} rows done, {len(todo)} to run")

    store, current = FeatureStore(paths.features), None
    for i, spec in enumerate(todo, 1):
        if spec.dialect != current:
            store.clear()
            current = spec.dialect
        pick = lambda name: views[name][views[name]["region"] == spec.dialect].reset_index(drop=True)
        subset = budget_subset(pick("heldout_pool"), spec.budget_minutes, spec.seed)
        row = run_one(model, processor, decoder, store, spec, subset, pick("heldout_valid"), pick("heldout_test"),
                      protocol, pretrain, paths.base10_final, paths.runs)
        append_row(paths.learning_curves, row)
        print(f"[{i}/{len(todo)}] {spec.name}: WER {row['wer']:.4f} (greedy {row['wer_greedy']:.4f}), "
              f"{row['updates']} updates, {row['seconds']:.0f} s")
    return pd.read_csv(paths.learning_curves)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["M1", "M2", "M3", "M4"])
    ap.add_argument("--dialects", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many runs")
    args = ap.parse_args()
    run(get_paths(False), args.methods, args.dialects, limit=args.limit)
