#!/usr/bin/env python
"""Attention capture and per-layer scoring signals for DSC and the H2O analogs.

Provides:
  patch_eager / unpatch_eager / capture_eager — chunked eager attention that is
    numerically identical to the stock implementation and streams out, per layer,
    the readout-row attention (plus optional question-row and cumulative-attention
    accumulators for baselines) without materializing the full attention matrix.
  rank_norm — ascending-rank normalization to [0, 1] (ties by position).
  q_suffix — chat-template suffix after the user turn (matches the kvpress pipeline).
  per_layer_signals — one scoring forward over [context + question + suffix +
    answer prefix] returning {"attn_last", "attn_obs", "attn_recv", ...} on the
    context-token axis.
"""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

# kvpress is a pip dependency (pip install kvpress); local modules resolve from this dir.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from longbench_protocol import context_ids                                # noqa: E402
import transformers.models.qwen3.modeling_qwen3 as q3                     # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import repeat_kv           # noqa: E402
import transformers.models.llama.modeling_llama as lmod                   # noqa: E402
import transformers.models.mistral.modeling_mistral as mmod               # noqa: E402

# ---- eager attention streaming capture (last readout row only, per layer) — avoids output_attentions OOM ----
# Note: patching is per module namespace — unregistered architectures are a silent no-op (nothing captured),
# so any new model family must be registered here.
_CAP = {"on": False}
_PATCH_MODS = (q3, lmod, mmod)
_ORIG_EAGER = {id(m): m.eager_attention_forward for m in _PATCH_MODS}


def patch_eager(fn):
    """Patch qwen3/llama/mistral eager attention with fn (model-general capture)."""
    for m in _PATCH_MODS:
        m.eager_attention_forward = fn


def unpatch_eager():
    for m in _PATCH_MODS:
        m.eager_attention_forward = _ORIG_EAGER[id(m)]


def capture_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    """Compute only attn_output (query-chunked), numerically identical to eager. If _CAP['on'], capture the
       readout row→ctx attention per layer (mean over heads). Full attn_weights are never stored (memory-safe)."""
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    B, Hq, S, d = query.shape
    Skey = key_states.shape[2]                       # cached decode: Skey = past+S (prefill: =S)
    past = Skey - S                                  # absolute query position offset (prefill: 0)
    out = torch.empty_like(query)
    cap = _CAP if _CAP.get("on") else None
    sw = getattr(module, "sliding_window", None)
    CH = _CAP.get("chunk", 1024)
    kidx = torch.arange(Skey, device=query.device)
    for q0 in range(0, S, CH):
        q1 = min(q0 + CH, S)
        qb = query[:, :, q0:q1, :]
        scores = torch.matmul(qb, key_states.transpose(2, 3)) * scaling
        rows = torch.arange(q0, q1, device=query.device) + past   # absolute position = past+local
        bad = kidx[None, :] > rows[:, None]
        if sw is not None:
            bad = bad | (kidx[None, :] <= rows[:, None] - sw)
        scores = scores.float().masked_fill(bad[None, None], float("-inf"))
        w = torch.softmax(scores, dim=-1).to(query.dtype)
        out[:, :, q0:q1, :] = torch.matmul(w, value_states)
        if cap is not None and q0 <= S - 1 < q1:
            cap["last_by_layer"][module.layer_idx] = w[0, :, (S - 1) - q0, :].float().mean(0).cpu()
        if cap is not None and cap.get("qlo") is not None and q1 > cap["qlo"]:
            lo = max(cap["qlo"], q0)                    # accumulate question-row observation window (for snapkv_q)
            seg = w[0, :, lo - q0:q1 - q0, :].float().mean(0).sum(0).cpu()
            acc = cap["obs_by_layer"].get(module.layer_idx)
            cap["obs_by_layer"][module.layer_idx] = seg if acc is None else acc + seg
        if cap is not None and cap.get("recv"):         # H2O: attention accumulated over all query rows (=heavy-hitter), memory-safe
            seg_all = w[0].float().mean(0).sum(0).cpu()  # mean heads, sum all q rows in chunk → (Skey,)
            acc = cap["recv_by_layer"].get(module.layer_idx)
            cap["recv_by_layer"][module.layer_idx] = seg_all if acc is None else acc + seg_all
        if cap is not None and cap.get("recv_ph"):      # H2O per-head: average query heads within each KV group → (nkv, Skey)
            grp = module.num_key_value_groups            # preserves original H2O's per-head heavy-hitter
            ph = w[0].float().sum(1)                     # sum all q rows in chunk → (Hq, Skey)
            ph = ph.view(ph.shape[0] // grp, grp, -1).mean(1).cpu()   # repeat_kv order = [kv0×grp, kv1×grp, ...]
            acc = cap["recv_ph_by_layer"].get(module.layer_idx)
            cap["recv_ph_by_layer"][module.layer_idx] = ph if acc is None else acc + ph
        del scores, w
    return out.transpose(1, 2).contiguous(), None



def q_suffix(tok, ctx):
    if tok.chat_template is None:
        return "\n"
    sep = "#" * (len(ctx) + 10)
    t = tok.apply_chat_template([{"role": "user", "content": ctx + sep}],
                                add_generation_prompt=True, tokenize=False)
    return t.split(sep)[1]


def rank_norm(x):
    """Rank-normalize a per-layer score to [0,1] (higher = keep). x:(S,) tensor."""
    order = x.argsort()
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(x.numel(), device=x.device)
    return ranks.float() / max(x.numel() - 1, 1)


@torch.no_grad()
def per_layer_signals(model, tok, ctx, ques, ans_prefix, max_ctx, phi=None, obs=False, attn_only=False,
                      recv=False, recv_ph=False):
    """One forward over [context+question] → per-layer qrel_raw/qrel_aniso/attn_last (all over context tokens).
       Attention uses eager streaming capture (readout row) to avoid OOM — patched only for the scoring forward, restored right after.
       If phi (d×d spectral-purification projection) is given, also computes align_mass[l] = cos(Φh,Φh_r)·‖Φh‖.
       attn_only=True (DSC-only): skip hidden states and qrel/aniso → attn_last only (memory/speed optimum at 31500)."""
    dev = model.device
    cids = context_ids(tok, ctx, max_ctx)
    qtxt = ques + q_suffix(tok, ctx) + ans_prefix
    qids = tok.encode(qtxt, add_special_tokens=False, return_tensors="pt")[0]
    Sctx = cids.shape[0]
    full = torch.cat([cids, qids])[None].to(dev)
    NL = model.config.num_hidden_layers
    patch_eager(capture_eager)
    _CAP.update(on=True, chunk=1024, last_by_layer={},
                qlo=(Sctx if obs else None), obs_by_layer={}, recv=recv, recv_by_layer={},
                recv_ph=recv_ph, recv_ph_by_layer={})
    try:
        out = model(full, use_cache=False, output_hidden_states=not attn_only)
    finally:
        _CAP.update(on=False, qlo=None, recv=False, recv_ph=False); unpatch_eager()
    lastL = _CAP.pop("last_by_layer", {})
    obsL = _CAP.pop("obs_by_layer", {})
    recvL = _CAP.pop("recv_by_layer", {})
    recvPH = _CAP.pop("recv_ph_by_layer", {})
    nq = full.shape[1] - Sctx
    raw, aniso, attn, am = {}, {}, {}, {}
    for l in range(NL):
        attn[l] = lastL[l][:Sctx]                                            # readout row→ctx (captured, hidden-independent)
        if attn_only:
            continue
        H = out.hidden_states[l + 1][0].float()
        Hc = H[:Sctx]; readout = H[-1]
        raw[l] = (F.normalize(Hc, dim=-1) @ F.normalize(readout, dim=-1)).cpu()
        mu = Hc.mean(0)
        aniso[l] = (F.normalize(Hc - mu, dim=-1) @ F.normalize(readout - mu, dim=-1)).cpu()
        if phi is not None:
            Hp = Hc @ phi; hrp = readout @ phi
            am[l] = ((F.normalize(Hp, dim=-1) @ F.normalize(hrp, dim=-1)) * Hp.norm(dim=-1)).cpu()
    del out; torch.cuda.empty_cache()
    ret = {"qrel_raw": raw, "qrel_aniso": aniso, "attn_last": attn, "align_mass": am,
           "Sctx": Sctx, "NL": NL}
    # Record readout provenance — log what scoring saw into the result artifact to prevent mismatch with the paper narrative.
    ret["readout"] = {"tok_id": int(qids[-1]), "tok": tok.decode(qids[-1:]),
                      "tail": tok.decode(qids[-24:]), "n_query_tokens": int(qids.shape[0]),
                      "saw_question": bool(ques), "saw_ans_prefix": bool(ans_prefix), "Sctx": Sctx}
    if obs:
        ret["attn_obs"] = {l: (v[:Sctx] / max(nq, 1)) for l, v in obsL.items()}   # question-row mean→ctx columns
    if recv:
        ret["attn_recv"] = {l: recvL[l][:Sctx] for l in recvL}                    # H2O: attention summed over all rows→ctx columns
    if recv_ph:
        ret["attn_recv_ph"] = {l: recvPH[l][:, :Sctx] for l in recvPH}            # H2O per-head: (nkv, Sctx)
    return ret
