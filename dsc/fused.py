"""One-pass DSC prefill and decoding.

The context, question, chat suffix, and answer prefix are prefetched once.  The
same forward both builds the KV cache and captures only the semantic-band
readout rows.  Context entries are then selected with the exact DSC scoring
rule; all question/prefix entries remain protected in the cache.
"""
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

from .capture import _CAP, patch_eager, unpatch_eager
from .profiling import resolve_profiled_band
from .scoring import context_ids, dsc_scores, q_suffix


@dataclass
class DSCSelection:
    score: torch.Tensor
    keep_mask: torch.Tensor
    kept_indices: torch.Tensor


def fused_attention(module, query, key, value, attention_mask, scaling,
                    dropout=0.0, **kwargs):
    """Fast attention output plus an O(n) semantic-band readout calculation."""
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    implicit_causal = attention_mask is None and query.shape[2] == key_states.shape[2]
    output = F.scaled_dot_product_attention(
        query, key_states, value_states, attn_mask=attention_mask,
        dropout_p=dropout if module.training else 0.0, is_causal=implicit_causal,
        scale=scaling,
    )
    cap = _CAP if _CAP.get("on") else None
    if cap is not None and module.layer_idx in cap["layers"] and query.shape[2] > 1:
        scores = torch.matmul(query[:, :, -1:, :], key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask[..., -1:, :key_states.shape[2]]
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        cap["last_by_layer"][module.layer_idx] = weights[0, :, 0].float().mean(0).cpu()
    return output.transpose(1, 2).contiguous(), None


def select_context(score, compression_ratio, n_sink=4, recent_frac=0.25):
    """Apply the same top-k, sink, and keep-budget recency rule as DSCPress."""
    seq = score.numel()
    n_kept = max(int(seq * (1 - compression_ratio)), 1)
    ranked = score.float().clone()
    ranked[:min(n_sink, seq)] = float("inf")
    if recent_frac > 0:
        recent = min(max(int(n_kept * recent_frac), 1), seq)
        ranked[-recent:] = float("inf")
    kept = ranked.topk(n_kept).indices
    mask = torch.zeros(seq, dtype=torch.bool, device=score.device)
    mask[kept] = True
    return DSCSelection(score=score, keep_mask=mask, kept_indices=kept)


def selection_from_attention(attention: Mapping[int, torch.Tensor], band: Sequence[int],
                             compression_ratio=0.9, pool_k=7, n_sink=4,
                             recent_frac=0.25):
    score = dsc_scores(attention, band, pool_k)
    return select_context(score, compression_ratio, n_sink, recent_frac)


def evict_cache(cache, keep_indices):
    """Apply one ascending, layer/head-shared index set to a DynamicCache."""
    keep_indices = keep_indices.sort().values
    for layer in cache.layers:
        idx = keep_indices.to(layer.keys.device)
        layer.keys = layer.keys.index_select(2, idx)
        layer.values = layer.values.index_select(2, idx)


@torch.no_grad()
def fused_prefill(model, tokenizer, context, question="", answer_prefix="",
                  compression_ratio=0.9, band=None, pool_k=7, n_sink=4,
                  recent_frac=0.25, max_ctx=None, profile_path=None,
                  band_size=6):
    """Build and compress a cache in one prefill; return cache/logits/selection.

    The returned ``original_length`` must be used for subsequent absolute RoPE
    positions even though the physical cache is shorter.
    """
    if band is None:
        model_name = getattr(model.config, "name_or_path", "") or ""
        resolved, _ = resolve_profiled_band(model_name, profile_path, band_size)
        band = range(resolved[0], resolved[1] + 1)
    band = tuple(band)
    if not band:
        raise ValueError("a non-empty semantic band is required")
    limit = max_ctx if max_ctx is not None else 10 ** 9
    cids = context_ids(tokenizer, context, limit)
    qids = tokenizer.encode(question + q_suffix(tokenizer, context) + answer_prefix,
                            add_special_tokens=False, return_tensors="pt")[0]
    if qids.numel() == 0:
        raise ValueError("question/chat suffix/answer prefix produced no readout token")
    context_length = int(cids.numel())
    full = torch.cat([cids, qids]).unsqueeze(0).to(model.device)
    patch_eager(fused_attention)
    _CAP.update(on=True, chunk=1024, layers=set(band), last_by_layer={})
    try:
        output = model(full, use_cache=True, output_hidden_states=False,
                       num_logits_to_keep=1)
    finally:
        _CAP.update(on=False, layers=None)
        unpatch_eager()
    captured = _CAP.pop("last_by_layer", {})
    missing = sorted(set(band) - set(captured))
    if missing:
        raise RuntimeError(f"attention capture missing semantic-band layers: {missing}")
    attention = {layer: captured[layer][:context_length] for layer in band}
    selection = selection_from_attention(attention, band, compression_ratio,
                                         pool_k, n_sink, recent_frac)
    query_indices = torch.arange(context_length, full.shape[1], device=selection.kept_indices.device)
    keep = torch.cat([selection.kept_indices, query_indices]).sort().values
    evict_cache(output.past_key_values, keep)
    return {
        "cache": output.past_key_values,
        "original_length": int(full.shape[1]),
        "first_logits": output.logits[:, -1].float(),
        "selection": selection,
        "context_length": context_length,
    }


@torch.no_grad()
def greedy_decode(model, tokenizer, prefill, max_new_tokens=50):
    """Greedy-decode from a fused prefill while preserving absolute positions."""
    cache = prefill["cache"]
    original_length = prefill["original_length"]
    token = prefill["first_logits"][0].argmax()
    generated = []
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    for step in range(max_new_tokens):
        generated.append(token)
        if int(token) in eos or step + 1 == max_new_tokens:
            break
        position = torch.tensor([[original_length + step]], device=model.device)
        output = model(input_ids=token.reshape(1, 1), past_key_values=cache,
                       position_ids=position, cache_position=position[0], use_cache=True,
                       num_logits_to_keep=1)
        token = output.logits[0, -1].argmax()
    return tokenizer.decode(torch.stack(generated), skip_special_tokens=True)


def fused_generate(model, tokenizer, context, question="", answer_prefix="",
                   max_new_tokens=50, **kwargs):
    prefill = fused_prefill(model, tokenizer, context, question, answer_prefix, **kwargs)
    return greedy_decode(model, tokenizer, prefill, max_new_tokens)
