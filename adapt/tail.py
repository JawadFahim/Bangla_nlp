"""Running only the top of the frozen model.

`hidden_states[16]` is the input to `encoder.layers[16]`; the rest of the model is
layers 16-23, then `encoder.layer_norm` (once, because do_stable_layer_norm=True),
then dropout and lm_head. TailRunner replays exactly that. Layers are called
through `__call__`, so hooks attached by DialectFiLMAdapters fire just as they do
in a full forward pass, and the same adapters work in both.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC


class _StopForward(Exception):
    pass


class TailRunner:
    def __init__(self, model: Wav2Vec2ForCTC, start_layer: int = 16):
        assert isinstance(model, Wav2Vec2ForCTC), f"expected Wav2Vec2ForCTC, got {type(model)}"
        assert model.config.do_stable_layer_norm, "the tail path assumes a stable-layer-norm encoder"
        self.model = model
        self.encoder = model.wav2vec2.encoder
        self.start_layer = start_layer

    def __call__(self, hidden: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        """hidden (B, T, H), frame_mask bool (B, T) -> logits (B, T, vocab)."""
        mask = 1.0 - frame_mask[:, None, None, :].to(dtype=hidden.dtype)
        mask = mask * torch.finfo(hidden.dtype).min
        mask = mask.expand(mask.shape[0], 1, mask.shape[-1], mask.shape[-1])
        for layer in self.encoder.layers[self.start_layer:]:
            hidden = layer(hidden, attention_mask=mask, output_attentions=False)[0]
        hidden = self.encoder.layer_norm(hidden)
        return self.model.lm_head(self.model.dropout(hidden))


def forward_to_layer(model: Wav2Vec2ForCTC, input_values: torch.Tensor, attention_mask: Optional[torch.Tensor],
                     layer: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the frozen lower layers only. Returns (hidden_states[layer], frame_mask)
    without spending time on the layers above it."""
    captured = {}

    def stop(_module, args, kwargs):
        captured["hidden"] = args[0]
        raise _StopForward

    handle = model.wav2vec2.encoder.layers[layer].register_forward_pre_hook(stop, with_kwargs=True)
    try:
        model.wav2vec2(input_values, attention_mask=attention_mask)
    except _StopForward:
        pass
    finally:
        handle.remove()
    hidden = captured["hidden"]
    lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)).to(torch.long)
    return hidden, frame_mask_from_lengths(lengths, hidden.shape[1])


def frame_mask_from_lengths(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    max_len = int(lengths.max()) if max_len is None else max_len
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


def pad_hidden(arrays: Sequence[np.ndarray], device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-clip cached arrays (T_i, H) -> padded float32 (B, T, H) plus frame mask."""
    lengths = torch.tensor([a.shape[0] for a in arrays], device=device)
    out = torch.zeros(len(arrays), int(lengths.max()), arrays[0].shape[1], device=device)
    for i, a in enumerate(arrays):
        out[i, : a.shape[0]] = torch.from_numpy(np.asarray(a, dtype=np.float32)).to(device)
    return out, frame_mask_from_lengths(lengths)


def trim_logits(logits: torch.Tensor, frame_mask: torch.Tensor) -> List[np.ndarray]:
    """Padded logits -> one float32 array per clip, real frames only."""
    arrays = logits.float().cpu().numpy()
    lengths = frame_mask.sum(-1).cpu().numpy()
    return [arrays[i, : lengths[i]] for i in range(len(lengths))]


def trainable_count(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)
