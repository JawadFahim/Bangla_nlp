"""IMPL-P4.1: which clips to label next.

S0 random   seeded shuffle, the baseline
S1 entropy  highest mean per-frame CTC entropy first
S2 diverse  round-robin over k-means clusters of pooled_l16, random inside a cluster
S3 hybrid   round-robin over the same clusters, highest entropy first inside each
S4 prosody  S3 with clusters fit on pooled_l16 plus per-clip F0 statistics (optional)

Clusters are fit once per dialect on the pool; entropy is recomputed each round
from the current adapted model, so "uncertain" means uncertain to the model being
adapted, not to the zero-shot one. Candidates never include already-labelled clips.
"""
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from asr_utils import load_audio, mean_frame_entropy
from scripts.cache_features import load_clip

STRATEGIES = ("S0", "S1", "S2", "S3", "S4")


def entropy_from_cache(root: str, clip_ids: List[str]) -> Dict[str, float]:
    return {c: mean_frame_entropy(load_clip(root, c, "logits")) for c in clip_ids}


def round0_scores(pool: pd.DataFrame, features_root: str, k: int, out_csv: str) -> pd.DataFrame:
    """IMPL-P4.1 output: zero-shot entropy and diversity cluster per pool clip."""
    rows = []
    for region, g in pool.groupby("region"):
        entropy = entropy_from_cache(features_root, g["clip_id"].tolist())
        clusters = fit_clusters(g, features_root, k)
        rows += [{"clip_id": c, "region": region, "entropy": entropy[c], "cluster_id": clusters[c]} for c in g["clip_id"]]
    scores = pd.DataFrame(rows)
    assert (scores["entropy"] >= 0).all() and scores["entropy"].nunique() > 1, "degenerate entropy scores"
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    scores.to_csv(out_csv, index=False)
    return scores


def f0_stats(audio_path: str, sr: int = 16000) -> np.ndarray:
    """mean F0, F0 range, F0 slope, voiced ratio. Hop 512 keeps pyin tolerable on CPU."""
    import librosa
    y = load_audio(audio_path, sr)
    f0, voiced, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr,
                                 frame_length=2048, hop_length=512)
    v = f0[voiced]
    if len(v) < 2:
        return np.zeros(4, dtype=np.float32)
    slope = np.polyfit(np.arange(len(v)), v, 1)[0]
    return np.array([v.mean(), v.max() - v.min(), slope, voiced.mean()], dtype=np.float32)


def cached_f0(f0_root: str, row) -> np.ndarray:
    path = os.path.join(f0_root, f"{row.clip_id}.npy")
    if os.path.exists(path):
        return np.load(path)
    stats = f0_stats(row.audio)
    os.makedirs(f0_root, exist_ok=True)
    np.save(path, stats)
    return stats


def fit_clusters(pool: pd.DataFrame, features_root: str, k: int, seed: int = 0,
                 f0_root: Optional[str] = None) -> Dict[str, int]:
    """clip_id -> cluster. Features are standardized so F0 is not drowned out."""
    X = np.stack([load_clip(features_root, c, "pooled_l16") for c in pool["clip_id"]])
    if f0_root is not None:
        X = np.hstack([X, np.stack([cached_f0(f0_root, r) for r in pool.itertuples()])])
    X = StandardScaler().fit_transform(X)
    labels = KMeans(n_clusters=min(k, len(pool)), n_init=10, random_state=seed).fit_predict(X)
    return dict(zip(pool["clip_id"], labels.tolist()))


def _take_until(ordered: List[str], durations: Dict[str, float], minutes: float) -> List[str]:
    picked, total = [], 0.0
    for c in ordered:
        if total >= minutes * 60:
            break
        picked.append(c)
        total += durations[c]
    return picked


def _round_robin(groups: List[List[str]]) -> List[str]:
    out, i = [], 0
    while any(i < len(g) for g in groups):
        out += [g[i] for g in groups if i < len(g)]
        i += 1
    return out


def select(strategy: str, candidates: pd.DataFrame, minutes: float, seed: int, entropy: Optional[Dict[str, float]] = None,
           clusters: Optional[Dict[str, int]] = None) -> List[str]:
    """Clip ids to label next, at least `minutes` long, from `candidates`."""
    assert strategy in STRATEGIES, strategy
    rng = np.random.default_rng(seed)
    ids = candidates["clip_id"].tolist()
    durations = dict(zip(ids, candidates["duration_s"]))
    if strategy == "S0":
        return _take_until([ids[i] for i in rng.permutation(len(ids))], durations, minutes)
    if strategy == "S1":
        return _take_until(sorted(ids, key=lambda c: -entropy[c]), durations, minutes)
    groups: Dict[int, List[str]] = {}
    for c in ids:
        groups.setdefault(clusters[c], []).append(c)
    ordered_groups = []
    for key in sorted(groups):
        g = groups[key]
        if strategy == "S2":
            ordered_groups.append([g[i] for i in rng.permutation(len(g))])
        else:
            ordered_groups.append(sorted(g, key=lambda c: -entropy[c]))
    return _take_until(_round_robin(ordered_groups), durations, minutes)
