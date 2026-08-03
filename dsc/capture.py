"""Streaming eager-attention capture of the readout row (memory-safe).

Replaces `eager_attention_forward` at the module namespace of the registered
architectures (Qwen3) with a numerically identical chunked
implementation that additionally records, per layer, the attention of the final
(readout) query row over all keys, averaged over heads. The full attention
matrix is never materialized, so 31.5k-token contexts fit where
`output_attentions=True` would OOM.

Note: unregistered architectures silently no-op (no capture) — add the modeling
module to `_PATCH_MODS` when porting to a new model family.
"""
import torch

import transformers.models.qwen3.modeling_qwen3 as _q3
from transformers.models.qwen3.modeling_qwen3 import repeat_kv


_CAP = {"on": False}
_PATCH_MODS = (_q3,)
_ORIG_EAGER = {id(m): m.eager_attention_forward for m in _PATCH_MODS}


def patch_eager(fn):
    for m in _PATCH_MODS:
        m.eager_attention_forward = fn


def unpatch_eager():
    for m in _PATCH_MODS:
        m.eager_attention_forward = _ORIG_EAGER[id(m)]


def capture_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    """Chunked eager attention, numerically identical to the stock implementation.
    When `_CAP['on']`, stores the readout-row attention per layer (heads averaged)."""
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    B, Hq, S, d = query.shape
    Skey = key_states.shape[2]                       # decode with cache: Skey = past + S
    out = torch.empty_like(query)
    cap = _CAP if _CAP.get("on") else None
    CH = _CAP.get("chunk", 1024)
    for q0 in range(0, S, CH):
        q1 = min(q0 + CH, S)
        qb = query[:, :, q0:q1, :]
        scores = torch.matmul(qb, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            mask = attention_mask
            if mask.shape[-2] != 1:
                mask = mask[..., q0:q1, :]
            scores = scores + mask[..., :Skey]
        w = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        w = torch.nn.functional.dropout(w, p=dropout, training=module.training)
        out[:, :, q0:q1, :] = torch.matmul(w, value_states)
        wanted = cap is not None and (
            cap.get("layers") is None or module.layer_idx in cap["layers"]
        )
        if wanted and q0 <= S - 1 < q1:
            cap["last_by_layer"][module.layer_idx] = w[0, :, (S - 1) - q0, :].float().mean(0).cpu()
        del scores, w
    return out.transpose(1, 2).contiguous(), None
