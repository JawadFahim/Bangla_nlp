"""Shared helpers for the data-efficient adaptation work (improvement.md IMPL-P0.3).

Normalization, region parsing and metrics are copied from
regspeech12_asr_baseline_local.ipynb so numbers stay comparable with Part A.
Run `python asr_utils.py` to reproduce the baseline WER/CER from predictions.csv.
"""
import torch  # noqa: F401  (must load before pandas on Windows, or c10.dll fails: WinError 1114)
import hashlib
import json
import os
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jiwer
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from bnunicodenormalizer import Normalizer

SAMPLE_RATE = 16000
REGIONS = [
    "Rangpur", "Kishoreganj", "Narail", "Chittagong", "Narsingdi", "Tangail",
    "Barishal", "Habiganj", "Sandwip", "Sylhet", "Noakhali", "Comilla",
]
PUBLISHED_REGION_WER = {
    "Comilla": 0.438, "Tangail": 0.440, "Rangpur": 0.473, "Narail": 0.606,
    "Narsingdi": 0.628, "Habiganj": 0.647, "Barishal": 0.701, "Sylhet": 0.831,
    "Chittagong": 0.849, "Noakhali": 0.875, "Sandwip": 0.876, "Kishoreganj": 0.894,
}
_REGION_LOOKUP = {r.lower(): r for r in REGIONS}
SPLIT_DIRS = {"train": "train", "validation": "valid", "test": "test"}
SPLIT_MANIFESTS = {"train": "train.xlsx", "validation": "valid.xlsx", "test": "test.xlsx"}
FILENAME_RE = re.compile(r"^(train|valid|test)_([a-z]+)_(\d+)\.wav$", re.IGNORECASE)


@dataclass
class Config:
    """Base-10 training settings: the values of the all-12 run, unless noted."""
    MODEL_ID: str = "ai4bharat/indicwav2vec_v1_bengali"  # gated on HF: accept terms, HF_TOKEN in .env
    BATCH_SIZE: int = 2
    GRAD_ACCUM: int = 16
    EVAL_BATCH_SIZE: int = 4
    LEARNING_RATE: float = 3e-4
    NUM_EPOCHS: int = 15
    WARMUP_STEPS: int = 500
    FP16: bool = True
    GRADIENT_CHECKPOINTING: bool = True
    MAX_TRAIN_SAMPLES: Optional[int] = None
    MAX_EVAL_SAMPLES: Optional[int] = None
    MAX_STEPS: int = -1  # -1 = use NUM_EPOCHS
    SAMPLE_RATE: int = SAMPLE_RATE
    SEED: int = 42
    USE_KENLM: bool = True
    BEAM_WIDTH: int = 100
    LM_ALPHA: float = 0.5
    LM_BETA: float = 1.5
    NORMALIZE_UNICODE: bool = True
    REMOVE_PUNCTUATION: bool = True
    OUTPUT_DIR: str = "./checkpoints_base10"
    RESUME_FROM: Optional[str] = None
    SAVE_STEPS: int = 200  # must equal EVAL_STEPS for load_best_model_at_end
    EVAL_STEPS: int = 200
    SAVE_TOTAL_LIMIT: int = 2
    EARLY_STOPPING_PATIENCE: int = 8  # counted in evals: 8 x 200 = 1,600 steps, close to the old 3 x 500
    DATALOADER_WORKERS: int = 0  # >0 gets OOM-killed on this 16 GB machine
    DATA_ROOT: str = "./models"
    REGIONS_USED: List[str] = field(default_factory=list)


def parse_region(file_name: str) -> str:
    """Canonical region from 'train_barishal_0001.wav'. Fails loudly on any
    other name: a silently skipped clip would corrupt per-region evaluation."""
    m = FILENAME_RE.match(file_name)
    assert m is not None, f"Filename {file_name!r} does not match '{{split}}_{{region}}_{{idx}}.wav'."
    region_token = m.group(2).lower()
    assert region_token in _REGION_LOOKUP, f"Unrecognized region {region_token!r} in {file_name!r}."
    return _REGION_LOOKUP[region_token]


def find_col(columns: Sequence[str], *keywords: str) -> Optional[str]:
    lowered = {c.lower(): c for c in columns}
    for kw in keywords:
        for lower, orig in lowered.items():
            if kw in lower:
                return orig
    return None


def load_manifest(data_root: str, split: str) -> pd.DataFrame:
    """One split as a frame with file_name, clip_id, text, region, audio, split."""
    root = Path(data_root)
    df = pd.read_excel(root / SPLIT_MANIFESTS[split])
    file_col = find_col(df.columns, "file_name", "filename", "file", "audio", "wav")
    text_col = find_col(df.columns, "transcript", "text", "sentence")
    assert file_col and text_col, f"No file/text column in {list(df.columns)}"
    df = df.rename(columns={file_col: "file_name", text_col: "text"})[["file_name", "text"]]
    df["text"] = df["text"].astype(str)
    df["region"] = df["file_name"].apply(parse_region)
    df["audio"] = df["file_name"].apply(lambda n: str(root / SPLIT_DIRS[split] / n))
    df["clip_id"] = df["file_name"].str.replace(".wav", "", regex=False)
    df["split"] = split
    return df


def load_audio(audio_path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Mono float32 at sample_rate. soundfile first (~4 ms per clip here, against
    ~190 ms through datasets.Audio); librosa for anything soundfile can't open."""
    try:
        audio, sr = sf.read(audio_path, dtype="float32")
    except Exception:
        audio, sr = librosa.load(audio_path, sr=None, mono=False)
        audio = audio.T if audio.ndim > 1 else audio
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sample_rate:
        audio = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=sample_rate)
    return np.asarray(audio, dtype=np.float32)


_bn_normalizer = Normalizer()
_word_cache: Dict[str, str] = {}
_BENGALI_PUNCT = "।॥‘’“”…"
_PUNCT_PATTERN = re.compile(f"[{re.escape(string.punctuation + _BENGALI_PUNCT)}]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def _normalize_word(word: str) -> str:
    # Same result as calling the normalizer directly; it is per-word and
    # deterministic, and too slow uncached for repeated evaluations.
    cached = _word_cache.get(word)
    if cached is None:
        cached = _bn_normalizer(word)["normalized"] or word
        _word_cache[word] = cached
    return cached


def normalize_bengali(text: str, normalize_unicode: bool = True, remove_punctuation: bool = True) -> str:
    """Normalize a Bengali transcript for training/evaluation."""
    if normalize_unicode:
        text = " ".join(_normalize_word(w) for w in text.split())
    if remove_punctuation:
        text = _PUNCT_PATTERN.sub(" ", text)
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def _prepare(refs: List[str], hyps: List[str], normalize_unicode: bool, remove_punctuation: bool):
    refs = [normalize_bengali(r, normalize_unicode, remove_punctuation) or " " for r in refs]
    hyps = [normalize_bengali(h, normalize_unicode, remove_punctuation) or " " for h in hyps]
    return refs, hyps


def compute_wer_cer(refs: List[str], hyps: List[str], normalize_unicode: bool = True,
                    remove_punctuation: bool = True) -> Dict[str, float]:
    refs, hyps = _prepare(refs, hyps, normalize_unicode, remove_punctuation)
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps)}


def per_utterance_errors(refs: List[str], hyps: List[str]) -> pd.DataFrame:
    """Word-level hits/S/D/I per utterance; the unit for bootstraps and S/D/I tables."""
    refs, hyps = _prepare(refs, hyps, True, True)
    rows = []
    for r, h in zip(refs, hyps):
        o = jiwer.process_words(r, h)
        rows.append({"n_ref_words": o.hits + o.substitutions + o.deletions, "hits": o.hits,
                     "substitutions": o.substitutions, "deletions": o.deletions, "insertions": o.insertions})
    out = pd.DataFrame(rows)
    out["n_edits"] = out["substitutions"] + out["deletions"] + out["insertions"]
    return out


def per_region_report(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Per-region and OVERALL WER/CER; pred_df has region, reference, hypothesis."""
    rows = []
    for region, g in pred_df.groupby("region"):
        rows.append({"region": region, "n_samples": len(g),
                     **compute_wer_cer(g["reference"].tolist(), g["hypothesis"].tolist())})
    rows.append({"region": "OVERALL", "n_samples": len(pred_df),
                 **compute_wer_cer(pred_df["reference"].tolist(), pred_df["hypothesis"].tolist())})
    return pd.DataFrame(rows).rename(columns={"wer": "WER", "cer": "CER"}).sort_values("WER").reset_index(drop=True)


def ordered_labels(tokenizer) -> List[str]:
    """Tokens ordered by id: pyctcdecode assumes labels[i] is logit column i."""
    return [t for t, _ in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1])]


def read_unigrams(arpa_path: str) -> List[str]:
    """Explicit utf-8 read, so a .bin LM keeps its unigrams and this doesn't depend
    on the Windows open() patch the old notebook applies to pyctcdecode."""
    unigrams, in_section = [], False
    with open(arpa_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "\\1-grams:":
                in_section = True
            elif line == "\\2-grams:":
                break
            elif in_section and line:
                parts = line.split("\t")
                if len(parts) >= 2:
                    unigrams.append(parts[1])
    assert unigrams, f"No unigrams found in {arpa_path}"
    return unigrams


def build_decoder(tokenizer, arpa_path: str, alpha: float = 0.5, beta: float = 1.5):
    from pyctcdecode import build_ctcdecoder
    lm_path = arpa_path[:-5] + ".bin" if arpa_path.endswith(".arpa") else arpa_path
    if not os.path.exists(lm_path):
        lm_path = arpa_path
    return build_ctcdecoder(labels=ordered_labels(tokenizer), kenlm_model_path=lm_path,
                            unigrams=read_unigrams(arpa_path), alpha=alpha, beta=beta)


def ctc_decode(logits_list: Sequence[np.ndarray], tokenizer, decoder=None, use_kenlm: bool = False,
               beam_width: int = 100) -> List[str]:
    """Decode per-clip logits (each (T, vocab), padding already trimmed).
    The flag is explicit: an available decoder is not used unless use_kenlm."""
    if use_kenlm:
        assert decoder is not None, "use_kenlm=True but no decoder was built"
        return [decoder.decode(np.asarray(lg, dtype=np.float32), beam_width=beam_width) for lg in logits_list]
    return [tokenizer.decode(np.argmax(lg, axis=-1)) for lg in logits_list]


def mean_frame_entropy(logits: np.ndarray) -> float:
    """Mean per-frame entropy (nats) of the CTC posteriors of one clip, (T, vocab).
    Selection strategy S1 and the inference review flag share this score."""
    lg = np.asarray(logits, dtype=np.float64)
    lg = lg - lg.max(axis=-1, keepdims=True)
    log_p = lg - np.log(np.exp(lg).sum(axis=-1, keepdims=True))
    return float(-(np.exp(log_p) * log_p).sum(axis=-1).mean())


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0,
                 weights: Optional[Sequence[float]] = None) -> Tuple[float, float, float]:
    """(point, lo, hi) over utterances. With weights the statistic is
    sum(values)/sum(weights), i.e. corpus WER from per-utterance edits and words."""
    values = np.asarray(values, dtype=np.float64)
    w = np.ones_like(values) if weights is None else np.asarray(weights, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(values), size=(n_resamples, len(values)))
    stats = values[idx].sum(axis=1) / np.maximum(w[idx].sum(axis=1), 1e-9)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(values.sum() / max(w.sum(), 1e-9)), float(lo), float(hi)


def paired_bootstrap_diff(edits_a: Sequence[float], edits_b: Sequence[float], n_words: Sequence[float],
                          n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """WER(a) - WER(b) on the same utterances, resampled jointly. Negative favours a."""
    a, b, w = (np.asarray(x, dtype=np.float64) for x in (edits_a, edits_b, n_words))
    assert len(a) == len(b) == len(w), "paired bootstrap needs identical test utterances"
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_resamples, len(a)))
    stats = (a[idx].sum(axis=1) - b[idx].sum(axis=1)) / np.maximum(w[idx].sum(axis=1), 1e-9)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float((a.sum() - b.sum()) / max(w.sum(), 1e-9)), float(lo), float(hi)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    preds = pd.read_csv("checkpoints/final/predictions.csv").fillna("")
    m = compute_wer_cer(preds["reference"].tolist(), preds["hypothesis"].tolist())
    print(f"all-12 test WER {m['wer']:.4f}  CER {m['cer']:.4f}")
    assert abs(m["wer"] - 0.6645) < 1e-3 and abs(m["cer"] - 0.3662) < 1e-3, "does not reproduce Part A"
    report = per_region_report(preds)
    baseline = pd.read_csv("checkpoints/final/region_report.csv").set_index("region")
    worst = (report.set_index("region")["WER"] - baseline["WER"]).abs().max()
    print(f"largest per-region WER difference vs region_report.csv: {worst:.2e}")
    assert worst < 1e-6, "per-region table does not reproduce"
    print("OK")
