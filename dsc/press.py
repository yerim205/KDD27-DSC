"""DSCPress — injects precomputed DSC scores into the kvpress eviction hook.

A thin ScorerPress: the (1, S) pooled band score is broadcast to every KV head,
so together with the identical `layer_scores` entry per layer the keep-mask is
shared across all layers and heads. Sink tokens and a recency floor (a fraction
of the *keep budget*, not of the sequence) are force-kept with +inf scores.
"""
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
from torch import nn

from kvpress.presses.scorer_press import ScorerPress


@dataclass
class DSCPress(ScorerPress):
    compression_ratio: float = 0.0
    n_sink: int = 4
    recent_frac: float = 0.25
    # layer_idx -> (1, S) score, higher = keep; identical tensor per layer for DSC.
    layer_scores: Dict[int, torch.Tensor] = field(default_factory=dict, repr=False)

    def score(self, module: nn.Module, hidden_states, keys, values, attentions, kwargs):
        b, h, seq, _ = keys.shape
        dev = keys.device
        s: Optional[torch.Tensor] = self.layer_scores.get(module.layer_idx)
        if s is None:
            # Layers without a score fall back to recency (never hit in normal use).
            base = torch.arange(seq, device=dev).float().expand(b, h, seq).clone()
        else:
            s = s.to(dev).float()
            if s.shape[-1] < seq:                      # alignment guard (normally equal)
                s = torch.nn.functional.pad(s, (0, seq - s.shape[-1]), value=s.min().item())
            s = s[..., :seq]
            if s.shape[0] != h:
                s = s.mean(0, keepdim=True).expand(h, seq) if s.shape[0] != 1 else s.expand(h, seq)
            base = s.unsqueeze(0).expand(b, h, seq).clone()
        sink = min(self.n_sink, seq)
        base[:, :, :sink] = float("inf")               # force-keep attention sinks
        if self.recent_frac > 0:                       # recency floor on the keep budget
            n_kept = max(int(seq * (1 - self.compression_ratio)), 1)
            recent = min(max(int(n_kept * self.recent_frac), 1), seq)
            base[:, :, -recent:] = float("inf")
        return base
