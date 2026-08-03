"""DSC scoring: band-attention capture, rank normalization, span smoothing."""
import torch
import torch.nn.functional as F

from .capture import _CAP, capture_eager, patch_eager, unpatch_eager


def context_ids(tokenizer, ctx, max_ctx):
    """Tokenize the context exactly as the kvpress pipeline prefill does
    (chat template applied to the context alone via a separator split), so the
    score axis and the compressed prefill stay aligned token-for-token."""
    if tokenizer.chat_template is None:
        text = (getattr(tokenizer, "bos_token", "") or "") + ctx
    else:
        separator = "#" * (len(ctx) + 10)
        kwargs = dict(add_generation_prompt=True, tokenize=False)
        try:
            templated = tokenizer.apply_chat_template(
                [{"role": "user", "content": ctx + separator}],
                enable_thinking=False, **kwargs,
            )
        except TypeError:
            templated = tokenizer.apply_chat_template(
                [{"role": "user", "content": ctx + separator}], **kwargs
            )
        text = templated.split(separator)[0]
    ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)[0]
    return ids[:max_ctx]


def q_suffix(tok, ctx):
    """Chat-template suffix that follows the user turn (matches the pipeline)."""
    if tok.chat_template is None:
        return "\n"
    sep = "#" * (len(ctx) + 10)
    kwargs = dict(add_generation_prompt=True, tokenize=False)
    try:
        t = tok.apply_chat_template([{"role": "user", "content": ctx + sep}],
                                    enable_thinking=False, **kwargs)
    except TypeError:
        t = tok.apply_chat_template([{"role": "user", "content": ctx + sep}], **kwargs)
    return t.split(sep)[1]


def rank_norm(x):
    """Per-layer scores to [0, 1] ranks (higher = keep); ties broken by position."""
    order = x.argsort()
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(x.numel(), device=x.device)
    return ranks.float() / max(x.numel() - 1, 1)


@torch.no_grad()
def capture_band_attention(model, tok, context, question="", answer_prefix="",
                           max_ctx=None):
    """Pass 1 of DSC: one eager forward over
    [context + question + chat suffix + answer prefix] with use_cache=False,
    capturing per layer the readout-row attention onto the context tokens.

    Returns ({layer: (Sctx,) tensor}, Sctx). The eager patch is installed only
    for this forward and removed in a finally block.
    """
    dev = model.device
    cids = context_ids(tok, context, max_ctx if max_ctx is not None else 10 ** 9)
    qtxt = question + q_suffix(tok, context) + answer_prefix
    qids = tok.encode(qtxt, add_special_tokens=False, return_tensors="pt")[0]
    Sctx = cids.shape[0]
    full = torch.cat([cids, qids])[None].to(dev)
    patch_eager(capture_eager)
    _CAP.update(on=True, chunk=1024, last_by_layer={})
    try:
        model(full, use_cache=False, output_hidden_states=False)
    finally:
        _CAP.update(on=False)
        unpatch_eager()
    lastL = _CAP.pop("last_by_layer", {})
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {l: lastL[l][:Sctx] for l in lastL}, Sctx


def dsc_scores(attn_last, band, pool_k=7):
    """Rank-normalize each band layer's readout attention, average over the band,
    then span-smooth with a centered average pool (zero-padded boundaries —
    validated; do not switch to count_include_pad=False)."""
    agg = torch.stack([rank_norm(attn_last[l]) for l in band]).mean(0)
    if pool_k > 1:
        assert pool_k % 2 == 1, "pool_k must be odd"
        agg = F.avg_pool1d(agg.view(1, 1, -1), kernel_size=pool_k,
                           stride=1, padding=pool_k // 2)[0, 0]
    return agg
