"""IMPL-P1.4 / P1.5: train and evaluate the base-10 backbone.

Same recipe as regspeech12_asr_baseline_local.ipynb Sections 6, 7, 10, with these
deliberate differences:
- ClipDataset reads WAVs with soundfile instead of datasets.Audio.
- The vocabulary comes from base-10 text only, and the tokenizer gets no <s>/</s>,
  which removes the two dead logit columns behind pyctcdecode's warning.
- Eval keeps argmax ids, not full logits (~5 GB of RAM saved over the valid set).
- Starts from MODEL_ID. Never from checkpoints/final, which has seen the held-out
  dialects (see improvement.md §F.1).
"""
import glob
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments, Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor,
)

from asr_utils import Config, compute_wer_cer, ctc_decode, load_audio, save_json
from adapt.tail import trim_logits


class ClipDataset(Dataset):
    def __init__(self, df: pd.DataFrame, sample_rate: int = 16000):
        self.paths = df["audio"].tolist()
        self.texts = df["normalized"].tolist()
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {"audio": load_audio(self.paths[i], self.sample_rate), "text": self.texts[i]}


@dataclass
class CTCCollator:
    processor: Wav2Vec2Processor
    sample_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.processor(audio=[f["audio"] for f in features], sampling_rate=self.sample_rate,
                               return_tensors="pt", padding=True, return_attention_mask=True)
        labels = self.processor.tokenizer([f["text"] for f in features], return_tensors="pt", padding=True)
        batch["labels"] = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        return batch


def build_processor(train_texts: List[str], out_dir: str, sample_rate: int = 16000) -> Wav2Vec2Processor:
    """Character vocabulary from normalized base-10 text. <pad> is the CTC blank."""
    chars = sorted(set("".join(train_texts)) - {" "})
    vocab = {c: i for i, c in enumerate(chars)}
    vocab["|"] = len(vocab)
    vocab["<unk>"] = len(vocab)
    vocab["<pad>"] = len(vocab)
    os.makedirs(out_dir, exist_ok=True)
    vocab_path = os.path.join(out_dir, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    tokenizer = Wav2Vec2CTCTokenizer(vocab_path, unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|",
                                     bos_token=None, eos_token=None)
    assert len(tokenizer) == len(vocab), f"tokenizer has {len(tokenizer)} tokens, vocab.json {len(vocab)}"
    extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=sample_rate, padding_value=0.0,
                                         do_normalize=True, return_attention_mask=True)
    return Wav2Vec2Processor(feature_extractor=extractor, tokenizer=tokenizer)


def build_model(cfg: Config, processor: Wav2Vec2Processor) -> Wav2Vec2ForCTC:
    model = Wav2Vec2ForCTC.from_pretrained(
        cfg.MODEL_ID, vocab_size=len(processor.tokenizer), pad_token_id=processor.tokenizer.pad_token_id,
        bos_token_id=None, eos_token_id=None, ctc_loss_reduction="mean",
        ignore_mismatched_sizes=True,  # checkpoint ships an 87-token CTC head; ours is rebuilt at our vocab size
    )
    model.freeze_feature_encoder()
    if cfg.GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
    return model


def latest_checkpoint(output_dir: str) -> Optional[str]:
    found = []
    for path in glob.glob(os.path.join(output_dir, "checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(path))
        if m and os.path.isfile(os.path.join(path, "trainer_state.json")):
            found.append((int(m.group(1)), path))
    return max(found)[1] if found else None


class StepTimer(TrainerCallback):
    """Seconds per optimizer step, the number to compare with the old ~79 s/step."""

    def __init__(self):
        self.times: List[float] = []
        self._last: Optional[float] = None

    def on_step_end(self, args, state, control, **kwargs):
        now = time.time()
        if self._last is not None:
            self.times.append(now - self._last)
        self._last = now

    def on_evaluate(self, args, state, control, **kwargs):
        self._last = None  # an eval pass is not a training step

    @property
    def mean_seconds(self) -> float:
        return float(np.mean(self.times)) if self.times else float("nan")


def train_base10(cfg: Config, train_df: pd.DataFrame, valid_df: pd.DataFrame, allow_resume: bool = True) -> Dict[str, Any]:
    """Train and save <OUTPUT_DIR>/final. Resumes from the newest checkpoint there."""
    if cfg.MAX_TRAIN_SAMPLES:
        train_df = train_df.sample(n=cfg.MAX_TRAIN_SAMPLES, random_state=cfg.SEED)
    if cfg.MAX_EVAL_SAMPLES:
        valid_df = valid_df.sample(n=cfg.MAX_EVAL_SAMPLES, random_state=cfg.SEED)

    processor = build_processor(train_df["normalized"].tolist(), cfg.OUTPUT_DIR, cfg.SAMPLE_RATE)
    model = build_model(cfg, processor)
    pad_id = processor.tokenizer.pad_token_id

    def preprocess_logits(logits, labels):
        return logits.argmax(dim=-1)

    def compute_metrics(pred):
        ids = pred.predictions.copy()
        ids[ids == -100] = pad_id
        labels = pred.label_ids.copy()
        labels[labels == -100] = pad_id
        hyps = processor.batch_decode(ids)
        refs = processor.batch_decode(labels, group_tokens=False)
        return compute_wer_cer(refs, hyps)

    timer = StepTimer()
    args = TrainingArguments(
        output_dir=cfg.OUTPUT_DIR, per_device_train_batch_size=cfg.BATCH_SIZE,
        per_device_eval_batch_size=cfg.EVAL_BATCH_SIZE, gradient_accumulation_steps=cfg.GRAD_ACCUM,
        learning_rate=cfg.LEARNING_RATE, num_train_epochs=cfg.NUM_EPOCHS, max_steps=cfg.MAX_STEPS,
        warmup_steps=cfg.WARMUP_STEPS, fp16=cfg.FP16 and torch.cuda.is_available(),
        gradient_checkpointing=cfg.GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.GRADIENT_CHECKPOINTING else None,
        save_steps=cfg.SAVE_STEPS, eval_steps=cfg.EVAL_STEPS, eval_strategy="steps", save_strategy="steps",
        save_total_limit=cfg.SAVE_TOTAL_LIMIT, load_best_model_at_end=True, metric_for_best_model="wer",
        greater_is_better=False, eval_accumulation_steps=20, remove_unused_columns=False,
        dataloader_num_workers=cfg.DATALOADER_WORKERS, dataloader_pin_memory=True, label_names=["labels"],
        report_to=[], logging_steps=50, seed=cfg.SEED,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=ClipDataset(train_df, cfg.SAMPLE_RATE),
        eval_dataset=ClipDataset(valid_df, cfg.SAMPLE_RATE), data_collator=CTCCollator(processor, cfg.SAMPLE_RATE),
        compute_metrics=compute_metrics, preprocess_logits_for_metrics=preprocess_logits,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.EARLY_STOPPING_PATIENCE), timer],
        tokenizer=processor.feature_extractor,
    )

    resume = cfg.RESUME_FROM or (latest_checkpoint(cfg.OUTPUT_DIR) if allow_resume else None)
    if resume:
        print(f"Resuming from {resume}")
        # transformers 4.44.2 calls torch.load without weights_only, and torch >=2.6
        # then refuses the numpy RNG state in rng_state.pth. The checkpoint comes
        # from this same environment, so allow it for the resume call only.
        original_load = torch.load
        torch.load = lambda *a, **k: original_load(*a, **{"weights_only": False, **k})
        try:
            trainer.train(resume_from_checkpoint=resume)
        finally:
            torch.load = original_load
    else:
        trainer.train()

    final_dir = os.path.join(cfg.OUTPUT_DIR, "final")
    os.makedirs(final_dir, exist_ok=True)
    trainer.model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    save_json({**asdict(cfg), "RESUMED_FROM": resume}, os.path.join(final_dir, "training_run_config.json"))
    best = trainer.state.best_metric
    print(f"Saved {final_dir}. Best valid WER {best}; mean {timer.mean_seconds:.1f} s per optimizer step "
          f"over {len(timer.times)} steps (old pipeline: ~79 s).")
    return {"final_dir": final_dir, "best_valid_wer": best, "seconds_per_step": timer.mean_seconds,
            "global_step": trainer.state.global_step}


def load_final(final_dir: str, device=None):
    """(model, processor) in eval mode; checks that head and tokenizer agree."""
    assert os.path.isdir(final_dir), f"{final_dir} does not exist. Train the base-10 model first."
    processor = Wav2Vec2Processor.from_pretrained(final_dir)
    model = Wav2Vec2ForCTC.from_pretrained(final_dir)
    assert model.config.vocab_size == len(processor.tokenizer), (
        f"model head has {model.config.vocab_size} outputs but the tokenizer has {len(processor.tokenizer)}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), processor


@torch.no_grad()
def infer_logits(model, processor, df: pd.DataFrame, batch_size: int = 4, sample_rate: int = 16000) -> List[np.ndarray]:
    """Per-clip logits in df order, padding trimmed. Sorted by length to limit padding."""
    device = next(model.parameters()).device
    order = np.argsort(df["n_samples"].to_numpy(), kind="stable")
    out: List[Optional[np.ndarray]] = [None] * len(df)
    paths = df["audio"].tolist()
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = processor(audio=[load_audio(paths[i], sample_rate) for i in ids], sampling_rate=sample_rate,
                          return_tensors="pt", padding=True, return_attention_mask=True)
        mask = batch["attention_mask"].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(batch["input_values"].to(device), attention_mask=mask).logits
        lengths = model._get_feat_extract_output_lengths(mask.sum(-1)).to(torch.long)
        frame_mask = torch.arange(logits.shape[1], device=device)[None] < lengths[:, None]
        for i, lg in zip(ids, trim_logits(logits, frame_mask)):
            out[i] = lg
    return out


def predictions_frame(df: pd.DataFrame, logits: List[np.ndarray], processor, decoder=None, use_kenlm: bool = False,
                      beam_width: int = 100) -> pd.DataFrame:
    hyps = ctc_decode(logits, processor.tokenizer, decoder, use_kenlm, beam_width)
    return pd.DataFrame({"clip_id": df["clip_id"].tolist(), "region": df["region"].tolist(),
                         "reference": df["transcript"].tolist(), "hypothesis": hyps})
