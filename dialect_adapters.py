"""Soft-dialect-conditioned bottleneck adapters for a (frozen) Wav2Vec2ForCTC.

Idea: a dialect posterior p(d | audio) over the 12 RegSpeech12 regions is turned
into a soft dialect embedding z = p @ E and used to FiLM-modulate small
bottleneck adapters attached to the top transformer layers. Because z is a
mixture, a wrong or uncertain dialect guess degrades gracefully toward the
unconditioned model instead of hard-routing to the wrong expert.

All adapters start as an exact identity (up-projection initialised to zero), so
the model is bit-identical to the fine-tuned checkpoint before training.
"""
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DialectFiLMAdapters(nn.Module):
    def __init__(self, hidden_size: int, layers: Iterable[int], n_dialects: int = 12,
                 d_emb: int = 32, bottleneck: int = 64):
        super().__init__()
        self.layers = list(layers)
        self.n_dialects = n_dialects
        self.emb = nn.Parameter(torch.randn(n_dialects, d_emb) * 0.02)
        self.down = nn.ModuleList(nn.Linear(hidden_size, bottleneck) for _ in self.layers)
        self.film = nn.ModuleList(nn.Linear(d_emb, 2 * bottleneck) for _ in self.layers)
        self.up = nn.ModuleList(nn.Linear(bottleneck, hidden_size) for _ in self.layers)
        for u in self.up:  # identity at init
            nn.init.zeros_(u.weight)
            nn.init.zeros_(u.bias)
        self.register_parameter("new_row", None)  # held-out dialect row, see add_dialect_row()
        self._z: Optional[torch.Tensor] = None
        self._handles = []

    # ---- extension for an unseen dialect (Part B methods M1/M3) ---------
    def add_dialect_row(self) -> None:
        """Append one row for a dialect the table has never seen. It is kept as
        a separate parameter so the pre-trained rows stay untouched and M1 can
        train exactly these d_emb numbers. Starts at the mean base row."""
        self.new_row = nn.Parameter(self.emb.detach().mean(dim=0, keepdim=True).clone())
        self.n_dialects += 1

    def freeze_all_but_new_row(self) -> None:
        """M1: only the new embedding row stays trainable."""
        assert self.new_row is not None, "call add_dialect_row() first"
        for p in self.parameters():
            p.requires_grad = False
        self.new_row.requires_grad = True

    def make_unconditioned(self) -> None:
        """M2/C1: plain bottleneck adapters. FiLM is zeroed and frozen so z = 0
        really is a no-op: film(0) is the Linear's bias, not zero, so without
        this `p=None` would still train per-layer constants."""
        for f in self.film:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)
        for p in list(self.film.parameters()) + [self.emb]:
            p.requires_grad = False

    def embedding_table(self) -> torch.Tensor:
        return self.emb if self.new_row is None else torch.cat([self.emb, self.new_row], dim=0)

    # ---- conditioning -------------------------------------------------
    def set_dialect_posterior(self, p: Optional[torch.Tensor]) -> None:
        """p: (batch, n_dialects) rows summing to 1 (soft or one-hot), or None
        for the unconditioned control (z = 0)."""
        self._z = None if p is None else p.to(self.emb.dtype) @ self.embedding_table()

    # ---- wiring into the backbone --------------------------------------
    def attach(self, model) -> "DialectFiLMAdapters":
        for h in self._handles:
            h.remove()
        self._handles = []
        enc_layers = model.wav2vec2.encoder.layers
        for k, layer_idx in enumerate(self.layers):
            self._handles.append(enc_layers[layer_idx].register_forward_hook(self._make_hook(k)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _make_hook(self, k: int):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            z = self._z if self._z is not None else h.new_zeros(h.size(0), self.emb.size(1))
            gamma, beta = self.film[k](z).chunk(2, dim=-1)
            a = F.gelu(self.down[k](h))
            a = a * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            h = h + self.up[k](a)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return hook


def freeze_backbone(model) -> None:
    for p in model.parameters():
        p.requires_grad = False
