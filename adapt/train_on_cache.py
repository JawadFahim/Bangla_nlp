"""IMPL-P3.1: adapt to one held-out dialect on cached h16 features.

M1  P2.2 adapters frozen + a new embedding row; train only that row (32 params)
M2  fresh unconditioned adapters, trained on the held-out budget alone
M3  P2.2 adapters + new row; train both
M4  no adapters; fine-tune layers 16-23, encoder.layer_norm and lm_head

M1 and M3 are oracle-conditioned: they are told the dialect, because the base-10
classifier cannot predict a dialect it never saw. Report them as such.

Every run follows the one training rule in configs/protocol.json: early stop on
held-out valid greedy WER. Held-out test is read once, after training, for the
reported number. The whole model stays in eval mode: no dropout or LayerDrop, so
cached and live paths agree. Each run keeps its best-valid weights.
"""
import copy
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from asr_utils import ctc_decode, compute_wer_cer, load_json, per_utterance_errors, save_json, sha256_file
from dialect_adapters import DialectFiLMAdapters, freeze_backbone
from adapt.tail import TailRunner, pad_hidden, trainable_count, trim_logits
from scripts.cache_features import load_clip

SCRIPT_VERSION = "1"


@dataclass(frozen=True)
class RunSpec:
    method: str
    dialect: str
    budget_minutes: float
    seed: int
    strategy: str = "S0"

    @property
    def name(self) -> str:
        suffix = "" if self.strategy == "S0" else f"_{self.strategy}"
        return f"{self.method}_{self.dialect}_{self.budget_minutes:g}min_{self.seed}{suffix}"


def budget_subset(pool: pd.DataFrame, minutes: float, seed: int) -> pd.DataFrame:
    """Seeded prefix of a shuffled pool, so a seed's budgets are nested (15 ⊂ 30 ⊂ ...)
    and curves are paired. Minutes come from real clip durations."""
    order = np.random.default_rng(seed).permutation(len(pool))
    shuffled = pool.iloc[order]
    n = int(np.searchsorted(shuffled["duration_s"].cumsum().to_numpy(), minutes * 60) + 1)
    assert shuffled["duration_s"].sum() >= minutes * 60, f"pool has under {minutes} minutes"
    return shuffled.iloc[:n].reset_index(drop=True)


class FeatureStore:
    """Cached features held as float16 in RAM once read. Clear between dialects."""

    def __init__(self, root: str):
        self.root = root
        self._h: Dict[str, np.ndarray] = {}

    def get(self, clip_id: str) -> np.ndarray:
        if clip_id not in self._h:
            self._h[clip_id] = load_clip(self.root, clip_id, "h16")
        return self._h[clip_id]

    def many(self, ids: List[str]) -> List[np.ndarray]:
        return [self.get(c) for c in ids]

    def clear(self) -> None:
        self._h.clear()


def encode_labels(tokenizer, texts: List[str]) -> List[List[int]]:
    """CTC targets, dropping <unk>: a character the head can't emit is not a target.
    Measured on the real split: no held-out character is missing from the vocab."""
    unk = tokenizer.unk_token_id
    return [[i for i in tokenizer(t).input_ids if i != unk] for t in texts]


def ctc_loss(logits: torch.Tensor, frame_mask: torch.Tensor, labels: List[List[int]], blank: int) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
    targets = torch.tensor([t for seq in labels for t in seq], device=logits.device)
    target_lengths = torch.tensor([len(seq) for seq in labels], device=logits.device)
    with torch.backends.cudnn.flags(enabled=False):
        return F.ctc_loss(log_probs, targets, frame_mask.sum(-1), target_lengths, blank=blank,
                          reduction="mean", zero_infinity=True)


def batches(n: int, batch_size: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    while True:
        order = rng.permutation(n)
        for i in range(0, n, batch_size):
            yield order[i:i + batch_size]


class Adaptation:
    """One method's trainable parts on the frozen base-10 model."""

    def __init__(self, model, method: str, protocol: dict, pretrain_path: Optional[str]):
        self.model, self.method, self.protocol = model, method, protocol
        self.device = next(model.parameters()).device
        self.tail = TailRunner(model)
        self.adapters: Optional[DialectFiLMAdapters] = None
        self._snapshot = None
        freeze_backbone(model)
        model.eval()
        if method in ("M1", "M2", "M3"):
            self.adapters = self._build_adapters(pretrain_path)
            self.adapters.to(self.device).attach(model)
        elif method == "M4":
            self._snapshot = copy.deepcopy(self._tail_state())
            for m in self._tail_modules():
                for p in m.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(f"unknown method {method!r}")

    def _tail_modules(self):
        enc = self.model.wav2vec2.encoder
        return list(enc.layers[self.tail.start_layer:]) + [enc.layer_norm, self.model.lm_head]

    def _tail_state(self) -> List[dict]:
        return [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self._tail_modules()]

    def _build_adapters(self, pretrain_path: Optional[str]) -> DialectFiLMAdapters:
        p = self.protocol
        hidden_size = self.model.config.hidden_size
        if self.method == "M2":
            adapters = DialectFiLMAdapters(hidden_size, p["adapter_layers"], n_dialects=1, d_emb=p["d_emb"],
                                           bottleneck=p["bottleneck"])
            adapters.make_unconditioned()
            return adapters
        assert pretrain_path and os.path.exists(pretrain_path), (
            f"{self.method} needs the IMPL-P2.2 pre-trained adapters, not found at {pretrain_path}. "
            "Without them the up-projections are zero and the embedding row gets no gradient.")
        meta = load_json(os.path.join(os.path.dirname(pretrain_path), "adapter_meta.json"))
        adapters = DialectFiLMAdapters(hidden_size, meta["layers"], n_dialects=len(meta["dialect_rows"]),
                                       d_emb=meta["d_emb"], bottleneck=meta["bottleneck"])
        adapters.load_state_dict(torch.load(pretrain_path, map_location="cpu", weights_only=True))
        adapters.add_dialect_row()
        if self.method == "M1":
            adapters.freeze_all_but_new_row()
        return adapters

    def parameters(self) -> List[torch.nn.Parameter]:
        mods = [self.adapters] if self.adapters is not None else self._tail_modules()
        return [p for m in mods for p in m.parameters() if p.requires_grad]

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def condition(self, batch_size: int) -> None:
        if self.adapters is None:
            return
        if self.method == "M2":
            self.adapters.set_dialect_posterior(None)
            return
        p = torch.zeros(batch_size, self.adapters.n_dialects, device=self.device)
        p[:, -1] = 1.0  # the new row: oracle dialect identity
        self.adapters.set_dialect_posterior(p)

    def forward(self, hidden_arrays: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden, frame_mask = pad_hidden(hidden_arrays, self.device)
        self.condition(hidden.shape[0])
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            return self.tail(hidden, frame_mask), frame_mask

    @torch.no_grad()
    def logits(self, store: FeatureStore, df: pd.DataFrame, batch_size: int) -> List[np.ndarray]:
        """Per-clip trimmed logits in df order."""
        order = np.argsort(df["n_samples"].to_numpy(), kind="stable")
        ids = df["clip_id"].tolist()
        out: List[Optional[np.ndarray]] = [None] * len(df)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            lg, fm = self.forward(store.many([ids[i] for i in chunk]))
            for i, arr in zip(chunk, trim_logits(lg, fm)):
                out[i] = arr
        return out

    def valid_wer(self, store: FeatureStore, valid_df: pd.DataFrame, tokenizer) -> float:
        lg = self.logits(store, valid_df, self.protocol["batch_size"])
        return compute_wer_cer(valid_df["transcript"].tolist(), ctc_decode(lg, tokenizer))["wer"]

    def weights(self) -> dict:
        if self.adapters is not None:
            return {k: v.detach().cpu().clone() for k, v in self.adapters.state_dict().items()}
        return {str(i): s for i, s in enumerate(copy.deepcopy(self._tail_state()))}

    def load_weights(self, weights: dict) -> None:
        if self.adapters is not None:
            self.adapters.load_state_dict(weights)
        else:
            for i, m in enumerate(self._tail_modules()):
                m.load_state_dict(weights[str(i)])

    def close(self) -> None:
        """Leave the backbone exactly as it was, for the next run in a sweep."""
        if self.adapters is not None:
            self.adapters.detach()
        if self._snapshot is not None:
            for m, state in zip(self._tail_modules(), self._snapshot):
                m.load_state_dict(state)
        freeze_backbone(self.model)


def train(ad: Adaptation, store: FeatureStore, train_df: pd.DataFrame, valid_df: pd.DataFrame, tokenizer, seed: int,
          lr: Optional[float] = None, log=None) -> dict:
    """The fixed training rule. Update 0 is evaluated too, so a run that never
    improves on valid keeps its starting weights."""
    p = ad.protocol
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = ad.parameters()
    opt = torch.optim.AdamW(params, lr=lr or p["lr"][ad.method], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=ad.device.type == "cuda")
    ids, labels = train_df["clip_id"].tolist(), encode_labels(tokenizer, train_df["normalized"].tolist())
    batch_iter = batches(len(ids), p["batch_size"], rng)

    best_wer = start_wer = ad.valid_wer(store, valid_df, tokenizer)
    best, bad, update, last_loss = ad.weights(), 0, 0, float("nan")
    for update in range(1, p["max_updates"] + 1):
        idx = next(batch_iter)
        lg, fm = ad.forward(store.many([ids[i] for i in idx]))
        loss = ctc_loss(lg, fm, [labels[i] for i in idx], tokenizer.pad_token_id)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, p["grad_clip"])
        scaler.step(opt)
        scaler.update()
        last_loss = float(loss.detach())
        if update % p["eval_every_updates"] == 0:
            wer = ad.valid_wer(store, valid_df, tokenizer)
            if log:
                log({"update": update, "loss": last_loss, "valid_wer": wer})
            if wer < best_wer:
                best_wer, best, bad = wer, ad.weights(), 0
            else:
                bad += 1
                if bad >= p["patience_evals"]:
                    break
    ad.load_weights(best)
    return {"updates": update, "start_valid_wer": start_wer, "best_valid_wer": best_wer, "last_loss": last_loss}


_hash_cache: Dict[Tuple[str, float], str] = {}


def backbone_hash(final_dir: str) -> str:
    path = os.path.join(final_dir, "model.safetensors")
    key = (path, os.path.getmtime(path))
    if key not in _hash_cache:
        _hash_cache[key] = sha256_file(path)
    return _hash_cache[key]


def save_run(run_dir: str, ad: Adaptation, spec: RunSpec, final_dir: str, tokenizer, train_df: pd.DataFrame,
             train_info: dict, metrics: dict, predictions: pd.DataFrame) -> None:
    """The artifact set of improvement.md §F.0."""
    os.makedirs(run_dir, exist_ok=True)
    torch.save(ad.weights(), os.path.join(run_dir, "adapter.pt"))
    save_json({**vars(spec), "lr": ad.protocol["lr"][spec.method], "protocol": ad.protocol, "train": train_info,
               "backbone": final_dir, "backbone_sha256": backbone_hash(final_dir), "vocab_size": len(tokenizer),
               "script_version": SCRIPT_VERSION, "date": time.strftime("%Y-%m-%d"),
               "conditioning": "oracle dialect identity" if spec.method in ("M1", "M3") else "none"},
              os.path.join(run_dir, "run_config.json"))
    if ad.adapters is not None:
        a = ad.adapters
        rows = load_json(os.path.join(ad.protocol["_pretrain_dir"], "adapter_meta.json"))["dialect_rows"] + [spec.dialect] \
            if a.new_row is not None else []
        save_json({"dialect_rows": rows, "layers": a.layers, "bottleneck": ad.protocol["bottleneck"],
                   "d_emb": ad.protocol["d_emb"], "n_dialects": a.n_dialects, "trainable_params": ad.n_trainable()},
                  os.path.join(run_dir, "adapter_meta.json"))
        if spec.method == "M1":
            torch.save(a.new_row.detach().cpu(), os.path.join(run_dir, "embedding_row.pt"))
    train_df[["clip_id", "duration_s"]].to_csv(os.path.join(run_dir, "selected_clips.csv"), index=False)
    save_json(metrics, os.path.join(run_dir, "metrics.json"))
    predictions.to_csv(os.path.join(run_dir, "predictions.csv"), index=False, encoding="utf-8")


def evaluate_on_test(ad: Adaptation, store: FeatureStore, test_df: pd.DataFrame, tokenizer, decoder,
                     beam_width: int) -> Tuple[dict, pd.DataFrame]:
    """The one place Phases 3 and 4 touch held-out test."""
    logits = ad.logits(store, test_df, ad.protocol["batch_size"])
    refs = test_df["transcript"].tolist()
    greedy = ctc_decode(logits, tokenizer)
    kenlm = ctc_decode(logits, tokenizer, decoder, use_kenlm=True, beam_width=beam_width) if decoder else greedy
    g, k = compute_wer_cer(refs, greedy), compute_wer_cer(refs, kenlm)
    preds = pd.DataFrame({"clip_id": test_df["clip_id"].tolist(), "region": test_df["region"].tolist(),
                          "reference": refs, "hypothesis": kenlm, "hypothesis_greedy": greedy})
    preds = pd.concat([preds, per_utterance_errors(refs, kenlm)], axis=1)
    return {"wer": k["wer"], "cer": k["cer"], "wer_greedy": g["wer"], "cer_greedy": g["cer"],
            "n_test_utterances": len(test_df), "decoding": "kenlm" if decoder else "greedy"}, preds


def run_one(model, processor, decoder, store: FeatureStore, spec: RunSpec, train_df: pd.DataFrame, valid_df: pd.DataFrame,
            test_df: pd.DataFrame, protocol: dict, pretrain_path: Optional[str], final_dir: str, runs_root: str) -> dict:
    """Train one (method, dialect, budget, seed), evaluate, save. Returns the CSV row."""
    started = time.time()
    protocol = {**protocol, "_pretrain_dir": os.path.dirname(pretrain_path or "")}
    ad = Adaptation(model, spec.method, protocol, pretrain_path)
    try:
        info = train(ad, store, train_df, valid_df, processor.tokenizer, spec.seed)
        metrics, preds = evaluate_on_test(ad, store, test_df, processor.tokenizer, decoder, protocol["beam_width"])
        info["trainable_params"] = ad.n_trainable()
        save_run(os.path.join(runs_root, spec.name), ad, spec, final_dir, processor.tokenizer, train_df, info, metrics, preds)
    finally:
        ad.close()
    return {"method": spec.method, "dialect": spec.dialect, "budget_minutes": spec.budget_minutes, "seed": spec.seed,
            "strategy": spec.strategy, **metrics, "best_valid_wer": info["best_valid_wer"],
            "start_valid_wer": info["start_valid_wer"], "updates": info["updates"], "n_train_clips": len(train_df),
            "train_minutes": train_df["duration_s"].sum() / 60, "trainable_params": info["trainable_params"],
            "seconds": round(time.time() - started, 1), "conditioning": "oracle" if spec.method in ("M1", "M3") else "none"}


def overfit_check(model, processor, store: FeatureStore, clips: pd.DataFrame, method: str, protocol: dict,
                  pretrain_path: Optional[str], steps: int, lr: Optional[float] = None) -> Tuple[float, float]:
    """IMPL-P3.1 acceptance: a few clips, no early stop. (first_loss, last_loss)."""
    protocol = {**protocol, "_pretrain_dir": os.path.dirname(pretrain_path or "")}
    ad = Adaptation(model, method, protocol, pretrain_path)
    try:
        ids, labels = clips["clip_id"].tolist(), encode_labels(processor.tokenizer, clips["normalized"].tolist())
        params = ad.parameters()
        opt = torch.optim.AdamW(params, lr=lr or protocol["lr"][method], weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=ad.device.type == "cuda")
        first = None
        for _ in range(steps):
            lg, fm = ad.forward(store.many(ids))
            loss = ctc_loss(lg, fm, labels, processor.tokenizer.pad_token_id)
            first = first if first is not None else float(loss.detach())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, protocol["grad_clip"])
            scaler.step(opt)
            scaler.update()
        return first, float(loss.detach())
    finally:
        ad.close()


def attach_saved_run(model, run_dir: str, final_dir: str) -> Tuple[Optional[DialectFiLMAdapters], dict]:
    """Load a saved adapter run onto its backbone, refusing any mismatch: a silently
    mismatched adapter gives plausible-looking but meaningless WER (§F.0)."""
    config = load_json(os.path.join(run_dir, "run_config.json"))
    assert config["backbone_sha256"] == backbone_hash(final_dir), f"{run_dir} was trained on a different backbone"
    assert config["vocab_size"] == model.config.vocab_size, "vocab size does not match the adapter run"
    assert config["method"] != "M4", "M4 runs replace the tail weights; load them with Adaptation.load_weights"
    meta = load_json(os.path.join(run_dir, "adapter_meta.json"))
    weights = torch.load(os.path.join(run_dir, "adapter.pt"), map_location="cpu", weights_only=True)
    n_base = weights["emb"].shape[0]
    adapters = DialectFiLMAdapters(model.config.hidden_size, meta["layers"], n_dialects=n_base, d_emb=meta["d_emb"],
                                   bottleneck=meta["bottleneck"])
    if "new_row" in weights:
        adapters.add_dialect_row()
    adapters.load_state_dict(weights)
    adapters.to(next(model.parameters()).device).eval().attach(model)
    return adapters, {**meta, "method": config["method"]}
