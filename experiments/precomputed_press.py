"""
PrecomputedScorePress — thin ScorerPress that injects per-(layer,head) Influence-KV
scores precomputed by the runner, so kvpress evicts per-head top-(1-cr).

Same injection pattern as fact_mask: Fisher gradients cannot be computed inside
score() during prefill (no_grad), so scores are precomputed in a 2-pass scheme
(separate forward+backward) and looked up by layer_idx here.
Scores come from fisher_kv.compute_fisher_scores(...)[key]: list[(n_kv_heads, S)].
"""
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
from torch import nn

from kvpress.presses.scorer_press import ScorerPress


@dataclass
class PrecomputedScorePress(ScorerPress):
    compression_ratio: float = 0.0
    n_sink: int = 4
    recent_frac: float = 0.0     # if >0, force this fraction of the keep budget onto recent tokens (H2O-style recency)
    fact_bonus: float = 0.0
    fact_mask: Optional[torch.Tensor] = field(default=None, repr=False)
    # layer_idx -> (n_kv_heads, S) scores (higher = keep). Injected by the runner.
    layer_scores: Dict[int, torch.Tensor] = field(default_factory=dict, repr=False)

    def score(self, module: nn.Module, hidden_states, keys, values, attentions, kwargs):
        b, h, seq, _ = keys.shape
        dev = keys.device
        s: Optional[torch.Tensor] = self.layer_scores.get(module.layer_idx)
        if s is None:
            # Layers without scores fall back to recency (keep the tail) — unused on the normal path.
            base = torch.arange(seq, device=dev).float().expand(b, h, seq).clone()
        else:
            s = s.to(dev).float()
            if s.shape[-1] < seq:                      # alignment safeguard (usually equal)
                s = torch.nn.functional.pad(s, (0, seq - s.shape[-1]), value=s.min().item())
            s = s[..., :seq]
            if s.shape[0] != h:                        # head-count mismatch: broadcast/average
                s = s.mean(0, keepdim=True).expand(h, seq) if s.shape[0] != 1 else s.expand(h, seq)
            base = s.unsqueeze(0).expand(b, h, seq).clone()
        if self.fact_bonus and self.fact_mask is not None and self.fact_mask.numel() >= seq:
            fact = self.fact_mask[:seq].to(dev).float().view(1, 1, seq)
            base = base + self.fact_bonus * fact
        sink = min(self.n_sink, seq)
        base[:, :, :sink] = float("inf")              # force-keep sink tokens
        if self.recent_frac > 0:                      # recency: force recent_frac of the keep budget onto recent tokens (H2O-style)
            n_kept = max(int(seq * (1 - self.compression_ratio)), 1)
            recent = min(max(int(n_kept * self.recent_frac), 1), seq)
            base[:, :, -recent:] = float("inf")
        return base
