"""IMPL-P2.1: cache the frozen base-10 outputs, and check the cache is faithful.

Per clip, padding trimmed, under <features>/<clip_id>/:
  h16.npy     float16 (T, H): hidden_states[16], the input to encoder.layers[16]
  logits.npy  float16 (T, vocab)
  pooled_l12.npy, pooled_l16.npy  float32 (H,): frame-mask mean of hidden_states[12] / [16]

verify_reconstruction() is a hard gate: Phase 3 refuses to start unless h16 ->
layers 16-23 -> encoder.layer_norm -> lm_head reproduces the direct logits.
"""
import os

import numpy as np
import pandas as pd
import torch

from asr_utils import load_audio, load_json, save_json, sha256_file
from adapt.tail import TailRunner, forward_to_layer, frame_mask_from_lengths, pad_hidden

PATH_TOLERANCE = 1e-3  # float32 rounding only
# float16 limits. Measured on 120 real clips: mean |logit diff| 0.001, 99.9 % of frames
# under 0.02, transcripts 0.05 % (greedy) / 0.23 % (KenLM) apart. The max is not gated:
# hidden values reach ~3,800, and float16 rounds those by units, which moved single
# logits by up to 0.49 without changing the prediction.
MAX_MEAN_DIFF = 0.01
MIN_FRAME_AGREEMENT = 0.999


def _clip_dir(root: str, clip_id: str) -> str:
    return os.path.join(root, clip_id)


def is_cached(root: str, clip_id: str) -> bool:
    return os.path.exists(os.path.join(_clip_dir(root, clip_id), "pooled_l16.npy"))


@torch.no_grad()
def run(model, processor, df: pd.DataFrame, root: str, batch_size: int = 4, sample_rate: int = 16000) -> dict:
    """Resume-safe: clips whose last file exists are skipped. float32 forward, so
    the logits saved here are the reference the gate compares against."""
    device = next(model.parameters()).device
    assert not model.training, "cache in eval mode, or dropout ends up in the features"
    todo = df[[not is_cached(root, c) for c in df["clip_id"]]].sort_values("n_samples")
    paths, ids = todo["audio"].tolist(), todo["clip_id"].tolist()
    for start in range(0, len(ids), batch_size):
        audio = [load_audio(p, sample_rate) for p in paths[start:start + batch_size]]
        batch = processor(audio=audio, sampling_rate=sample_rate, return_tensors="pt", padding=True,
                          return_attention_mask=True)
        mask = batch["attention_mask"].to(device)
        # Capture hidden_states[12] and [16] with hooks: output_hidden_states=True would
        # hold all 25 layers on the GPU at once and fill 8 GB on long clips.
        hidden = {}
        handles = [model.wav2vec2.encoder.layers[k].register_forward_pre_hook(
            lambda _m, args, k=k: hidden.__setitem__(k, args[0])) for k in (12, 16)]
        try:
            logits = model(batch["input_values"].to(device), attention_mask=mask).logits
        finally:
            for handle in handles:
                handle.remove()
        lengths = model._get_feat_extract_output_lengths(mask.sum(-1)).to(torch.long)
        fm = frame_mask_from_lengths(lengths, logits.shape[1]).unsqueeze(-1).float()
        pooled = {k: ((hidden[k] * fm).sum(1) / fm.sum(1)).cpu().numpy() for k in (12, 16)}
        h16, logits = hidden[16].cpu().numpy(), logits.cpu().numpy()
        for i, clip_id in enumerate(ids[start:start + batch_size]):
            d = _clip_dir(root, clip_id)
            os.makedirs(d, exist_ok=True)
            n = int(lengths[i])
            np.save(os.path.join(d, "h16.npy"), h16[i, :n].astype(np.float16))
            np.save(os.path.join(d, "logits.npy"), logits[i, :n].astype(np.float16))
            np.save(os.path.join(d, "pooled_l12.npy"), pooled[12][i])
            np.save(os.path.join(d, "pooled_l16.npy"), pooled[16][i])  # written last: marks the clip complete
        done = start + len(audio)
        if done % (batch_size * 100) < batch_size:
            print(f"  cached {done}/{len(ids)}")
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(root) for f in fs)
    print(f"Feature cache: {len(df)} clips, {size / 1024 ** 3:.2f} GB in {root}")
    return {"clips": len(df), "gb": size / 1024 ** 3}


def load_clip(root: str, clip_id: str, name: str = "h16") -> np.ndarray:
    return np.load(os.path.join(_clip_dir(root, clip_id), f"{name}.npy"))


@torch.no_grad()
def verify_reconstruction(model, processor, df: pd.DataFrame, root: str, final_dir: str, gate_path: str, n_clips: int = 6,
                          sample_rate: int = 16000) -> dict:
    """The hard gate, on a padded batch of mixed lengths, against a live float32
    forward pass (logits.npy is float16, too coarse to be the reference near |30|):
      path:  live h16 -> tail must equal the full model, up to float32 error
      cache: cached float16 h16 -> tail must pick the same frames, with a small mean error
    Writes the gate file Phase 3 checks."""
    assert not model.training
    device = next(model.parameters()).device
    picks = df.sort_values("n_samples").iloc[np.linspace(0, len(df) - 1, min(n_clips, len(df))).astype(int)]
    ids = picks["clip_id"].tolist()
    batch = processor(audio=[load_audio(p, sample_rate) for p in picks["audio"]], sampling_rate=sample_rate,
                      return_tensors="pt", padding=True, return_attention_mask=True)
    values, mask = batch["input_values"].to(device), batch["attention_mask"].to(device)
    reference = model(values, attention_mask=mask).logits
    tail = TailRunner(model)

    live_hidden, frame_mask = forward_to_layer(model, values, mask, tail.start_layer)
    path_diff = float((tail(live_hidden, frame_mask) - reference)[frame_mask].abs().max())

    hidden, cached_mask = pad_hidden([load_clip(root, c, "h16") for c in ids], device)
    assert cached_mask.shape == frame_mask.shape and bool((cached_mask == frame_mask).all()), "cached frame counts differ"
    cached = tail(hidden, cached_mask)
    difference = (cached - reference)[frame_mask].abs()
    cache_mean, cache_max = float(difference.mean()), float(difference.max())
    agreement = float((cached.argmax(-1) == reference.argmax(-1))[frame_mask].float().mean())

    passed = path_diff < PATH_TOLERANCE and cache_mean < MAX_MEAN_DIFF and agreement >= MIN_FRAME_AGREEMENT
    result = {"path_max_abs_diff": path_diff, "cache_mean_abs_diff": cache_mean, "cache_max_abs_diff": cache_max,
              "frame_agreement": agreement, "path_tolerance": PATH_TOLERANCE, "max_mean_diff": MAX_MEAN_DIFF,
              "min_frame_agreement": MIN_FRAME_AGREEMENT,
              "passed": passed, "clips": ids, "model_sha256": sha256_file(os.path.join(final_dir, "model.safetensors"))}
    save_json(result, gate_path)
    print(f"Reconstruction gate over {len(ids)} clips: path {path_diff:.2e}, cache mean {cache_mean:.2e} (max {cache_max:.2e}), "
          f"same argmax on {100 * agreement:.3f} % of frames -> {'PASS' if passed else 'FAIL'}")
    assert passed, "Cache does not reproduce the model. Fix IMPL-P2.1 before any Phase 3 work."
    return result


def assert_gate_passed(gate_path: str, final_dir: str) -> None:
    assert os.path.exists(gate_path), f"Hard gate not run: {gate_path} missing. Run IMPL-P2.1 first."
    gate = load_json(gate_path)
    assert gate["passed"], "Reconstruction gate failed; Phase 3 must not run."
    current = sha256_file(os.path.join(final_dir, "model.safetensors"))
    assert gate["model_sha256"] == current, "Backbone changed since the gate ran; rebuild the feature cache."
