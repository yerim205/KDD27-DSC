"""
PrecomputedScorePress — runner에서 precompute한 per-(layer,head) Influence-KV 점수를 주입해
kvpress가 head별 top-(1-cr)로 evict 하게 하는 얇은 ScorerPress.

fact_mask 주입 패턴과 동일: Fisher gradient는 prefill 중(no_grad) score() 안에서 못 만들므로
2-pass(별도 forward+backward)로 미리 만든 점수를 layer_idx별로 꺼내 준다.
점수는 fisher_kv.compute_fisher_scores(...)[key]: list[(n_kv_heads, S)].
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
    recent_frac: float = 0.0     # >0이면 keep 예산 중 이 비율을 최근 토큰에 강제 할당(H2O식 recency)
    fact_bonus: float = 0.0
    fact_mask: Optional[torch.Tensor] = field(default=None, repr=False)
    # layer_idx -> (n_kv_heads, S) 점수 (클수록 keep). runner에서 주입.
    layer_scores: Dict[int, torch.Tensor] = field(default_factory=dict, repr=False)

    def score(self, module: nn.Module, hidden_states, keys, values, attentions, kwargs):
        b, h, seq, _ = keys.shape
        dev = keys.device
        s: Optional[torch.Tensor] = self.layer_scores.get(module.layer_idx)
        if s is None:
            # 점수 없는 layer는 recency fallback (뒤쪽 keep) — 정상 경로에선 안 쓰임.
            base = torch.arange(seq, device=dev).float().expand(b, h, seq).clone()
        else:
            s = s.to(dev).float()
            if s.shape[-1] < seq:                      # 정렬 안전장치 (보통 동일)
                s = torch.nn.functional.pad(s, (0, seq - s.shape[-1]), value=s.min().item())
            s = s[..., :seq]
            if s.shape[0] != h:                        # head 수 불일치 시 broadcast/평균
                s = s.mean(0, keepdim=True).expand(h, seq) if s.shape[0] != 1 else s.expand(h, seq)
            base = s.unsqueeze(0).expand(b, h, seq).clone()
        if self.fact_bonus and self.fact_mask is not None and self.fact_mask.numel() >= seq:
            fact = self.fact_mask[:seq].to(dev).float().view(1, 1, seq)
            base = base + self.fact_bonus * fact
        sink = min(self.n_sink, seq)
        base[:, :, :sink] = float("inf")              # sink 강제 보존
        if self.recent_frac > 0:                      # recency: keep 예산의 recent_frac을 최근 토큰에 강제(H2O식)
            n_kept = max(int(seq * (1 - self.compression_ratio)), 1)
            recent = min(max(int(n_kept * self.recent_frac), 1), seq)
            base[:, :, -recent:] = float("inf")
        return base
