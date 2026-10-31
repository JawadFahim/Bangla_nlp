"""IMPL-P2.2: pre-train the shared SD-FiLM adapters on the 10 base dialects.

M1 and M3 start from this. It is required, not an optimisation: the up-projections
start at zero, so without pre-training an embedding row gets exactly zero gradient.

Input path: live forward through the frozen layers 0-15, not cached h16. The cap of
4,000 updates at batch 4 is about one pass over base-10 train, so a ~25 GB cache
would be read about once. Caching only pays above one epoch.

Dialects are drawn with probability proportional to n_d^0.5 (improvement.md §3-C),
since Sylhet alone is a third of the data. Conditioning is the true dialect, which
is known for these clips. Held-out dialects are never touched here.
"""
import os
import time
from typing import List, Optional

import numpy as np
import pandas as pd
import torch

from asr_utils import compute_wer_cer, ctc_decode, load_audio, save_json
from dialect_adapters import DialectFiLMAdapters, freeze_backbone
from adapt.tail import TailRunner, forward_to_layer, trainable_count, trim_logits
from adapt.train_on_cache import backbone_hash, ctc_loss, encode_labels


def sampling_weights(regions: pd.Series, temperature: float) -> np.ndarray:
    counts = regions.value_counts()
    weights = regions.map(lambda r: counts[r] ** temperature / counts[r]).to_numpy(dtype=np.float64)
    return weights / weights.sum()


def _inputs(processor, paths: List[str], device, sample_rate: int = 16000):
    batch = processor(audio=[load_audio(p, sample_rate) for p in paths], sampling_rate=sample_rate,
                      return_tensors="pt", padding=True, return_attention_mask=True)
    return batch["input_values"].to(device), batch["attention_mask"].to(device)


def _forward(model, tail, adapters, processor, df: pd.DataFrame, row_of: dict):
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
        values, mask = _inputs(processor, df["audio"].tolist(), device)
        hidden, frame_mask = forward_to_layer(model, values, mask, adapters.layers[0])
    p = torch.zeros(len(df), adapters.n_dialects, device=device)
    p[torch.arange(len(df)), torch.tensor([row_of[r] for r in df["region"]], device=device)] = 1.0
    adapters.set_dialect_posterior(p)
    with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
        return tail(hidden.float(), frame_mask), frame_mask


@torch.no_grad()
def _valid_wer(model, tail, adapters, processor, valid_df: pd.DataFrame, row_of: dict, batch_size: int) -> float:
    ordered = valid_df.sort_values("n_samples")
    hyps = []
    for start in range(0, len(ordered), batch_size):
        lg, fm = _forward(model, tail, adapters, processor, ordered.iloc[start:start + batch_size], row_of)
        hyps += ctc_decode(trim_logits(lg, fm), processor.tokenizer)
    return compute_wer_cer(ordered["transcript"].tolist(), hyps)["wer"]


def run(model, processor, train_df: pd.DataFrame, valid_df: pd.DataFrame, base10_regions: List[str], protocol: dict,
        out_dir: str, final_dir: str, valid_clips: Optional[int] = None) -> dict:
    """Saves adapters.pt (best valid), adapter_meta.json, run_config.json, train_log.csv."""
    p = protocol
    device = next(model.parameters()).device
    freeze_backbone(model)
    model.eval()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    row_of = {r: i for i, r in enumerate(base10_regions)}
    tail = TailRunner(model)
    adapters = DialectFiLMAdapters(model.config.hidden_size, p["adapter_layers"], n_dialects=len(base10_regions),
                                   d_emb=p["d_emb"], bottleneck=p["bottleneck"]).to(device).attach(model)
    n_params = trainable_count(adapters)
    n_valid = valid_clips or p["pretrain_valid_clips"]
    per_region = max(1, n_valid // len(base10_regions))
    valid_sub = valid_df.groupby("region", group_keys=False).head(per_region).reset_index(drop=True)

    labels = encode_labels(processor.tokenizer, train_df["normalized"].tolist())
    weights = sampling_weights(train_df["region"], p["pretrain_temperature"])
    params = list(adapters.parameters())
    opt = torch.optim.AdamW(params, lr=p["pretrain_lr"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    started = time.time()
    start_wer = best_wer = _valid_wer(model, tail, adapters, processor, valid_sub, row_of, p["pretrain_batch_size"])
    print(f"valid WER at update 0 (adapters are identity): {start_wer:.4f} on {len(valid_sub)} clips")
    best = {k: v.detach().cpu().clone() for k, v in adapters.state_dict().items()}
    bad, log, update = 0, [], 0
    try:
        for update in range(1, p["pretrain_max_updates"] + 1):
            idx = rng.choice(len(train_df), size=p["pretrain_batch_size"], replace=False, p=weights)
            lg, fm = _forward(model, tail, adapters, processor, train_df.iloc[idx], row_of)
            loss = ctc_loss(lg, fm, [labels[i] for i in idx], processor.tokenizer.pad_token_id)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, p["grad_clip"])
            scaler.step(opt)
            scaler.update()
            if update % p["pretrain_eval_every_updates"] == 0:
                wer = _valid_wer(model, tail, adapters, processor, valid_sub, row_of, p["pretrain_batch_size"])
                log.append({"update": update, "loss": float(loss.detach()), "valid_wer": wer,
                            "minutes": (time.time() - started) / 60})
                print(f"update {update}: loss {float(loss.detach()):.3f}, valid WER {wer:.4f}")
                if wer < best_wer:
                    best_wer, bad = wer, 0
                    best = {k: v.detach().cpu().clone() for k, v in adapters.state_dict().items()}
                else:
                    bad += 1
                    if bad >= p["patience_evals"]:
                        break
    finally:
        adapters.detach()

    os.makedirs(out_dir, exist_ok=True)
    torch.save(best, os.path.join(out_dir, "adapters.pt"))
    pd.DataFrame(log).to_csv(os.path.join(out_dir, "train_log.csv"), index=False)
    save_json({"dialect_rows": base10_regions, "layers": adapters.layers, "bottleneck": p["bottleneck"],
               "d_emb": p["d_emb"], "n_dialects": len(base10_regions), "trainable_params": n_params},
              os.path.join(out_dir, "adapter_meta.json"))
    result = {"updates": update, "start_valid_wer": start_wer, "best_valid_wer": best_wer, "valid_clips": len(valid_sub),
              "input_path": "live forward", "trainable_params": n_params, "minutes": (time.time() - started) / 60}
    save_json({**result, "backbone": final_dir, "backbone_sha256": backbone_hash(final_dir), "protocol": p},
              os.path.join(out_dir, "run_config.json"))
    print(f"Pre-training done: {result}")
    return result
