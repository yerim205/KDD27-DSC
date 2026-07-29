"""
H2OPress — faithful prefill-time analog of H2O (Heavy-Hitter Oracle, Zhang et al. 2023).

Core of the reference implementation (SOTA/H2O-main/h2o_hf/utils_real_drop/modify_llama.py):
  - hh_score = attn_score_cache.sum(0).sum(1)           # raw accumulated attention received (per head)
  - keep = top-`hh_size` heavy tokens (outside the recent window) ∪ last `recent_size` recent tokens
  - defaults heavy_ratio = recent_ratio = 0.1 (50/50 budget split), per-head.
The original is dynamic at decode time, but this comparison uses the prefill-compression
protocol (same as SnapKV/KVzip/CQ-KV), so we implement a *faithful prefill analog*:
heavy scores from prefill-time attention, with the recency window force-kept.
Differences from ObservedAttentionPress = (1) added recency window (2) raw sum (no normalization, matching H2O).
Requires eager attention.
"""
from dataclasses import dataclass

import torch
from torch import nn

from kvpress.presses.scorer_press import ScorerPress


@dataclass
class H2OPress(ScorerPress):
    compression_ratio: float = 0.0
    recent_frac: float = 0.5   # fraction of the keep budget given to the recent window (original default 50/50)

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        assert attentions is not None, 'H2OPress requires attn_implementation="eager"'
        bsz, nkv, k, _ = keys.shape
        nh = module.config.num_attention_heads
        grp = nh // nkv
        # heavy-hitter: raw accumulated attention received (same as original hh_score), per kv-head
        hh = attentions.sum(dim=2)                       # (bsz, nh, k)
        hh = hh.view(bsz, nkv, grp, k).mean(dim=2)       # (bsz, nkv, k)
        # force-keep the recency window: set last `recent` scores to +inf so ScorerPress top-k always keeps them
        n_kept = max(int(k * (1 - self.compression_ratio)), 1)
        recent = min(max(int(n_kept * self.recent_frac), 1), n_kept)
        if recent > 0:
            hh[..., -recent:] = float("inf")
        return hh
