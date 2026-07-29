"""
H2OPress — faithful prefill-time analog of H2O (Heavy-Hitter Oracle, Zhang et al. 2023).

원본(SOTA/H2O-main/h2o_hf/utils_real_drop/modify_llama.py) 핵심:
  - hh_score = attn_score_cache.sum(0).sum(1)           # raw 누적 attention received (per head)
  - keep = top-`hh_size` heavy (recent window 제외 영역서) ∪ 마지막 `recent_size` recent
  - 기본 heavy_ratio = recent_ratio = 0.1 (budget 50/50 분할), per-head.
원본은 decode-time 동적이나, 본 비교는 prefill-compression 프로토콜(SnapKV/KVzip/CQ-KV와 동일)이므로
prefill 시점 attention으로 heavy 점수를 잡고 recency window를 강제 보존하는 *faithful prefill analog*로 구현.
ObservedAttentionPress와의 차이 = (1) recency window 추가 (2) raw-sum(정규화 안 함, H2O와 동일).
eager(attention) 필요.
"""
from dataclasses import dataclass

import torch
from torch import nn

from kvpress.presses.scorer_press import ScorerPress


@dataclass
class H2OPress(ScorerPress):
    compression_ratio: float = 0.0
    recent_frac: float = 0.5   # keep 예산 중 recent window 비율 (원본 기본 50/50)

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        assert attentions is not None, 'H2OPress requires attn_implementation="eager"'
        bsz, nkv, k, _ = keys.shape
        nh = module.config.num_attention_heads
        grp = nh // nkv
        # heavy-hitter: raw 누적 attention received (원본 hh_score와 동일), per kv-head
        hh = attentions.sum(dim=2)                       # (bsz, nh, k)
        hh = hh.view(bsz, nkv, grp, k).mean(dim=2)       # (bsz, nkv, k)
        # recency window 강제 보존: 마지막 recent개를 +inf → ScorerPress top-k가 무조건 keep
        n_kept = max(int(k * (1 - self.compression_ratio)), 1)
        recent = min(max(int(n_kept * self.recent_frac), 1), n_kept)
        if recent > 0:
            hh[..., -recent:] = float("inf")
        return hh
