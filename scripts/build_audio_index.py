"""IMPL-P1.1, changed from the plan: an index of the audio, without a decoded copy.

The plan called for pre-decoding every WAV to float16 .npy. Measured here, the
WAVs are already 16 kHz mono and soundfile reads one in ~4 ms, so a ~14 GB copy
would save nothing; the ~190 ms per clip of the old pipeline was datasets.Audio
overhead, which ClipDataset avoids. float16 would also lose precision on the
PCM_32 and FLOAT clips. Everything downstream needs only this index.
"""
import torch  # noqa: F401  (must load before pandas on Windows, or c10.dll fails: WinError 1114)
import argparse
import os
import sys

import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.abspath("."))
from asr_utils import load_manifest, normalize_bengali  # noqa: E402

EXPECTED = {"train": 17049, "validation": 2132, "test": 2132}


def run(data_root: str, out_path: str, limit_per_region=None) -> pd.DataFrame:
    frames = []
    for split in EXPECTED:
        df = load_manifest(data_root, split)
        if limit_per_region:
            df = df.groupby("region").head(limit_per_region).reset_index(drop=True)
        infos = [sf.info(p) for p in df["audio"]]
        df["n_samples"] = [i.frames for i in infos]
        df["sample_rate"] = [i.samplerate for i in infos]
        df["channels"] = [i.channels for i in infos]
        df["duration_s"] = [i.frames / i.samplerate for i in infos]
        df["normalized"] = df["text"].map(normalize_bengali)
        frames.append(df)
    index = pd.concat(frames, ignore_index=True).rename(columns={"text": "transcript"})

    counts = index["split"].value_counts().to_dict()
    if not limit_per_region:
        assert counts == EXPECTED, f"clip counts {counts} != expected {EXPECTED}"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    index.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Indexed {counts}; {index['duration_s'].sum() / 3600:.1f} h of audio -> {out_path}")
    non_standard = index[(index["sample_rate"] != 16000) | (index["channels"] != 1)]
    print(f"clips needing resample/downmix: {len(non_standard)}")
    return index


def load_index(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", keep_default_na=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./models")
    ap.add_argument("--out", default="cache/audio/index.csv")
    args = ap.parse_args()
    run(args.data_root, args.out)
