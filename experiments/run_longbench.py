#!/usr/bin/env python
"""Experiment 1 (go/no-go) — does semantic-layer focus beat all-layer qattn on F1? Viability test of the layer-selection novelty.

step1 sweep: supporting-fact attn_last AUC is ~0.5 (noise) at surface layers (L0-19); signal appears only in the semantic band (L23-28).
Hypothesis: if each layer evicts by its own attention, surface layers evict on noise. Applying the semantic band's
     consensus to all layers (= evict by the judgment of reliable layers) should do better.

methods (query-conditioned, per-layer PrecomputedScorePress, shared recent_frac/sink):
  snapkv / full                                      ← baseline
  qattn_perlayer = each layer uses its own attn_last[l]  ← 'all-layer' (the qattn of gate3/4)
  qattn_bandmean = all layers use mean_{L∈band} rank(attn_last[L])  ← 'semantic-layer focus'
  qattn_bandmin  = min_{L∈band} rank(attn_last[L])    ← 'layer-consistency filter' (must rank high at every band layer)

Key contrasts (paired CI):
  bandmean − perlayer  = layer-selection contribution (novelty go/no-go; must be significantly positive)
  bandmin  − bandmean  = consistency-filter contribution
  bandmean − snapkv    = does the SOTA margin come from the layer axis
Output: results/run_longbench.json / .txt
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

# kvpress is a pip dependency (pip install kvpress); local modules resolve from this dir.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import pipeline as hf_pipeline                            # noqa: E402
from kvpress import SnapKVPress                                             # noqa: E402
from calculate_metrics import dataset2metric                              # noqa: E402
from precomputed_press import PrecomputedScorePress                            # noqa: E402
from longbench_protocol import CTX_PREFIX, Q_TEMPLATE, ANS_PREFIX, MAXNEW  # noqa: E402
from attention_signals import per_layer_signals, rank_norm, patch_eager, capture_eager  # noqa: E402

TASKS = ["qasper", "2wikimqa", "hotpotqa", "musique", "multifieldqa_en"]
OURS = ["qattn_perlayer", "qattn_bandmean", "qattn_bandmin", "qattn_wl", "qattn_autoband", "qattn_comb", "qattn_qirs",
        "snapkv_q", "qattn_bandmean_pool", "snapkv_q_band", "qattn_autoband_pool",
        "qattn_para_min", "qattn_bandmean_pool_raw"]  # snapkv_q*/pool = control/ablation arms, para_min = gate21, _raw = Table4 arm without rank-norm
LAST_KEEP_FRAC = None                                # gate22: per-doc keep_frac last used by adaptive
N_SINK = 4                                           # 20260710: number of sink tokens force-kept in keep-set (bandmean_pool family only, --n_sink)
POOL_K = 7                                           # 20260711 Fig5c: pooling width for bandmean_pool family (odd, --pool_k). 7 = validated default
BASELINES = ["h2o", "streaming", "knorm", "expected_attention", "tova", "pyramidkv", "adakv", "criticalkv"]
# obs-window methods that need the original-paper setting (question at end of prefill = inside the observation window) — same ctx transform as snapkv_orig
ORIG_PREFILL = {"snapkv_orig", "pyramidkv", "adakv", "criticalkv", "chunkkv_orig"}
WL = None                                       # axis-1 probe w(L) weights (loaded in main)
AUTOBAND = None                                 # axis-1 probe sensitivity top-6 layers (discrete auto-band)
PHI = None                                      # PSM: spectral purification projection (for qattn_comb/mmr, built in main)


def is_ours(name):
    """mmr/sentunit/adaptive variants encode their parameters in the name: qattn_mmr:{lam}:{gate}[:raw],
    qattn_sentunit:{max|mean}, qattn_adaptive:{tau}"""
    return (name in OURS or name.startswith("qattn_mmr") or name.startswith("qattn_sentunit")
            or name.startswith("qattn_adaptive") or name in ("h2o_stream", "h2o_perhead"))


def sent_units(tok, cids, max_len=80):
    """Token-level sentence/clause boundaries (punctuation/newlines, linguistic structure — no attention used). Unit cap 80 tok."""
    units, start = [], 0
    ids = cids.tolist()
    for i, tid in enumerate(ids):
        t = tok.decode([tid])
        if any(c in t for c in ".!?\n") or i - start + 1 >= max_len:
            units.append((start, i + 1)); start = i + 1
    if start < len(ids):
        units.append((start, len(ids)))
    return units


@torch.no_grad()
def qirs_score(model, tok, ctx, raw_q, max_ctx, band):
    """QIRS: band representation difference (1−cos) under the specific question vs a same-length generic-question prefix, rank-mean → (Sctx,)."""
    import torch.nn.functional as Fn
    from run_anchor_bench import context_ids
    from qirs_probe import make_prefixes
    dev = model.device
    cids = context_ids(tok, ctx, max_ctx).tolist()
    qp, rp = make_prefixes(tok, raw_q)
    P = len(qp)
    xq = torch.tensor(qp + cids)[None].to(dev)
    xr = torch.tensor(rp + cids)[None].to(dev)
    oq = model(xq, use_cache=False, output_hidden_states=True)
    hq = [oq.hidden_states[L + 1][0, P:].float() for L in band]
    del oq; torch.cuda.empty_cache()
    orr = model(xr, use_cache=False, output_hidden_states=True)
    hr = [orr.hidden_states[L + 1][0, P:].float() for L in band]
    del orr; torch.cuda.empty_cache()
    R = torch.stack([rank_norm((1.0 - Fn.cosine_similarity(a, b, dim=-1)).cpu()) for a, b in zip(hq, hr)])
    return R.mean(0)


@torch.no_grad()
def mmr_embed(model, tok, ctx, max_ctx, band, phi):
    """MMR redundancy space: band mean-pooled hidden → L2-norm (both raw and Φ-purified) — (Sctx, d)."""
    import torch.nn.functional as Fn
    from run_anchor_bench import context_ids
    dev = model.device
    ids = context_ids(tok, ctx, max_ctx)[None].to(dev)
    o = model(ids, use_cache=False, output_hidden_states=True)
    H = torch.stack([o.hidden_states[L + 1][0].float() for L in band]).mean(0)
    del o; torch.cuda.empty_cache()
    return dict(raw=Fn.normalize(H, dim=-1), psm=Fn.normalize(H @ phi, dim=-1))


def mmr_scores(s, E, lam, gate, cr, recent_frac, n_sink=4):
    """Greedy marginal-utility selection: argmax_i s_i − λ·max_{j∈kept} cos(E_i,E_j).
    Initial kept set = sink+recent tokens the press force-keeps (budget-proportional) → penalize redundancy with already-covered info first.
    If gate>0, adjacent pairs with |i−j|≤gate are exempt (preserves phrase continuity; only long-range redundancy is penalized).
    Returns selection-order-encoded scores (selected: 10+reverse rank ≫ unselected base<1) → press top-k = the greedy solution."""
    dev = E.device
    N = E.shape[0]
    s = s.to(dev).float()
    n_kept = max(int(N * (1 - cr)), 1)
    recent = min(max(int(n_kept * recent_frac), 1), N)
    kept = torch.zeros(N, dtype=torch.bool, device=dev)
    kept[:min(n_sink, N)] = True; kept[N - recent:] = True
    pos = torch.arange(N, device=dev)
    sims0 = E @ E[kept].T
    if gate:
        sims0[(pos[:, None] - pos[kept][None, :]).abs() <= gate] = -1.0
    best = sims0.max(1).values
    out = s.clone().cpu()
    n_sel = min(max(n_kept - int(kept.sum()), 0) + 32, int((~kept).sum()))
    cand = ~kept
    neg = torch.tensor(-1e9, device=dev)
    for k in range(n_sel):
        util = torch.where(cand, s - lam * best, neg)
        i = int(util.argmax())
        out[i] = 10.0 + float(n_sel - k)
        cand[i] = False
        sim_i = E @ E[i]
        if gate:
            sim_i[(pos - i).abs() <= gate] = -1.0
        best = torch.maximum(best, sim_i)
    return out


def make_press(name, cr, recent_frac, sig, band):
    if name == "full":
        return None
    if name in ("snapkv", "snapkv_orig"):       # snapkv_orig: original-paper setting (question included in the compressed prefill; handled in the loop)
        return SnapKVPress(compression_ratio=cr)
    if name in ("chunkkv", "chunkkv_orig"):      # ChunkKV: SnapKV scores at chunk (20) granularity — kvpress built-in, memory-safe
        from kvpress import ChunkKVPress                    # _orig = question-included prefill (fairness rerun)

        class ChunkKVEager(ChunkKVPress):
            """Eager-attention compat: the kvpress hook passes attention weights
            through even with output_attentions=False; null them so the wrapped
            press keeps its prerope-query scoring path."""
            def compress(self, module, hidden_states, keys, values, attentions, kwargs):
                return super().compress(module, hidden_states, keys, values, None, kwargs)

        return ChunkKVEager(SnapKVPress(compression_ratio=cr), chunk_length=20)
    if name == "adakv":                          # AdaKV (2024): SnapKV scores + per-head adaptive budget
        from kvpress import AdaKVPress
        return AdaKVPress(SnapKVPress(compression_ratio=cr))
    if name == "criticalkv":                     # CriticalKV (2025): value-norm-corrected 2-stage selection
        from kvpress import CriticalKVPress
        return CriticalKVPress(SnapKVPress(compression_ratio=cr))
    if name in BASELINES:                       # gate15 baseline suite (kvpress built-ins + gate2 H2O)
        if name == "h2o":
            from h2o_press import H2OPress
            return H2OPress(compression_ratio=cr)
        from kvpress import (StreamingLLMPress, KnormPress, ExpectedAttentionPress,
                             TOVAPress, PyramidKVPress)
        cls = dict(streaming=StreamingLLMPress, knorm=KnormPress, expected_attention=ExpectedAttentionPress,
                   tova=TOVAPress, pyramidkv=PyramidKVPress)[name]
        return cls(compression_ratio=cr)
    if is_ours(name):
        NL = sig["NL"]
        if name == "h2o_stream":               # H2O (our pipeline): per-layer cumulative attention (recv) heavy-hitter + recent 50%
            ls = {l: sig["attn_recv"][l].unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)
        if name == "h2o_perhead":              # control: same per-KV-head heavy-hitter as original H2O (differs only in head granularity)
            ls = {l: sig["attn_recv_ph"][l] for l in range(NL)}          # (nkv, S)
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)
        if name.startswith("qattn_mmr"):       # MMR marginal utility: redundancy penalty redirects budget to new info (incl. blind spots)
            import torch.nn.functional as Fn
            _, lam, gt, *rest = name.split(":")
            E = sig["mmr_E"]["raw" if "raw" in rest else "psm"]
            s_att = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            if "pool" in rest:                 # post-gate16 method = band+pooling → re-validate MMR on top of it
                s_att = Fn.avg_pool1d(s_att.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
            agg = mmr_scores(rank_norm(s_att), E, float(lam), int(gt), cr, recent_frac)
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name == "snapkv_q":                  # SnapKV+Q: question-row observation-window attention, per-layer self-judgment + pooling (k=7)
            import torch.nn.functional as Fn
            ls = {l: Fn.avg_pool1d(sig["attn_obs"][l].view(1, 1, -1), kernel_size=7,
                                   stride=1, padding=3)[0] for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name.startswith("qattn_sentunit"):   # semantic-unit selection: boundaries from linguistic structure, attention = within-unit evidence
            _, agg_kind = name.split(":")
            s_att = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            out = torch.empty_like(s_att)
            for a, b in sig["sent_units"]:
                seg = s_att[a:b]
                out[a:b] = seg.max() if agg_kind == "max" else seg.mean()
            agg = rank_norm(out) + 0.001 * s_att        # unit score dominates + within-unit tiebreak (for the budget boundary)
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name == "qattn_para_min":            # gate21: question-paraphrase consensus — keep only surface-form-invariant tokens (min after pooling)
            import torch.nn.functional as Fn

            def _pooled(src):
                a = torch.stack([rank_norm(src[l]) for l in band]).mean(0)
                return Fn.avg_pool1d(a.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
            agg = torch.minimum(_pooled(sig["attn_last"]), _pooled(sig["attn_last_b"]))
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name.startswith("qattn_adaptive"):   # gate22: selection order = bandmean_pool, cutoff = attention-mass coverage τ
            import torch.nn.functional as Fn
            tau = float(name.split(":")[1])
            agg = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            s = Fn.avg_pool1d(agg.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
            p = torch.stack([sig["attn_last"][l] for l in band]).mean(0).clamp_min(0)
            p[:4] = 0.0                         # exclude sink mass (preregistered), then renormalize
            p = p / p.sum().clamp_min(1e-9)
            csum = p[torch.argsort(s, descending=True)].cumsum(0)
            k = int((csum < tau).sum().item()) + 1
            kf = min(max(k / s.shape[0], 0.03), 0.5)
            global LAST_KEEP_FRAC
            LAST_KEEP_FRAC = kf
            ls = {l: s.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=1.0 - kf, recent_frac=recent_frac, n_sink=4,
                                         layer_scores=ls)
        if name in ("qattn_bandmean_pool", "snapkv_q_band", "qattn_autoband_pool",
                    "qattn_bandmean_pool_raw"):   # ablation/final forms (+pooling); _raw = raw-weight mean without rank-norm
            import torch.nn.functional as Fn
            src = sig["attn_obs"] if name == "snapkv_q_band" else sig["attn_last"]
            layers = AUTOBAND if name == "qattn_autoband_pool" else band
            if name == "qattn_bandmean_pool_raw":
                agg = torch.stack([src[l].float() for l in layers]).mean(0)
            else:
                agg = torch.stack([rank_norm(src[l]) for l in layers]).mean(0)
            agg = Fn.avg_pool1d(agg.view(1, 1, -1), kernel_size=POOL_K, stride=1, padding=POOL_K // 2)[0, 0]
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=N_SINK, layer_scores=ls)
        if name == "qattn_perlayer":
            ls = {l: sig["attn_last"][l].unsqueeze(0) for l in range(NL)}
        elif name == "qattn_wl":               # axis-1 probe: query-sensitivity weighted spectrum (replaces the band hyperparameter)
            agg = sum(WL[l] * rank_norm(sig["attn_last"][l]) for l in range(NL))
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
        elif name == "qattn_autoband":         # axis-1 probe, discrete: bandmean over sensitivity top-6 layers (positions are data-driven)
            R = torch.stack([rank_norm(sig["attn_last"][l]) for l in AUTOBAND])
            ls = {l: R.mean(0).unsqueeze(0) for l in range(NL)}
        elif name == "qattn_comb":             # PSM: combine attention + purified-representation content (align_mass) (complementarity F1)
            s_att = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            s_am = torch.stack([rank_norm(sig["align_mass"][l]) for l in band]).mean(0)
            agg = rank_norm(s_att) + rank_norm(s_am)
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
        elif name == "qattn_qirs":             # QIRS: combine attention + question-induced representation change (non-attention semantic signal)
            s_att = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            agg = rank_norm(s_att) + rank_norm(sig["qirs"])
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
        else:
            R = torch.stack([rank_norm(sig["attn_last"][l]) for l in band])   # (|band|, Sctx)
            agg = R.mean(0) if name == "qattn_bandmean" else R.min(0).values
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
        return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--methods", default="full,snapkv,qattn_perlayer,qattn_bandmean,qattn_bandmin")
    ap.add_argument("--ratios", default="0.5,0.7,0.9")
    ap.add_argument("--docs_per_task", type=int, default=20)
    ap.add_argument("--doc_offset", type=int, default=0)   # gate13B: start index for fresh-docs confirmation
    ap.add_argument("--save_pred", action="store_true")    # gate20: save generations for faithfulness evaluation
    ap.add_argument("--max_ctx", type=int, default=8000)
    ap.add_argument("--recent_frac", type=float, default=0.25)
    ap.add_argument("--n_sink", type=int, default=4)       # 20260710 keep-rule exp: 0 disables forced sink retention (bandmean_pool family only)
    ap.add_argument("--pool_k", type=int, default=7)       # 20260711 Fig5c sweep: pooling width for bandmean_pool family (odd). 1 = no smoothing
    ap.add_argument("--band_lo", type=int, default=23)
    ap.add_argument("--band_hi", type=int, default=28)
    ap.add_argument("--wl_json", default="results/axis1_sensitivity.json")
    ap.add_argument("--para_json", default="results/paraphrases.json")   # gate21
    ap.add_argument("--score_q", default="orig", choices=["orig", "para1"])  # gate21 Arm2: swap only the scoring question
    ap.add_argument("--stream_gen", action="store_true")   # long ctx (31500): generation also via streaming eager (memory-safe). full/DSC only (no attn weights needed)
    ap.add_argument("--align_trunc", action="store_true")  # LongBench-standard truncation alignment: middle-truncate ctx at document entry so total(ctx+question)==max_ctx (same budget as snapkv_orig) → directly comparable with prior baselines (their_full/h2o/chunkkv/d2o)
    ap.add_argument("--q_first", action="store_true")      # Fig5 control: put the question at the very start of prefill (same prompt for all methods). No question appended at generation
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--device_map", default="", help="auto = multi-GPU sharding (70B); restrict via CUDA_VISIBLE_DEVICES")
    ap.add_argument("--out", default="results/run_longbench.json")
    args = ap.parse_args()
    global WL, AUTOBAND, N_SINK, POOL_K
    N_SINK = args.n_sink
    POOL_K = args.pool_k
    assert POOL_K >= 1 and POOL_K % 2 == 1, "--pool_k must be odd"
    if "qattn_wl" in args.methods or "qattn_autoband" in args.methods:
        d = json.load(open(Path(__file__).resolve().parent / args.wl_json))
        WL = d["w"]; AUTOBAND = sorted(d["top6"])

    HERE = Path(__file__).resolve().parent
    out = HERE / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in args.tasks.split(",") if t]
    methods = args.methods.split(",")
    ratios = [float(x) for x in args.ratios.split(",")]
    band = list(range(args.band_lo, args.band_hi + 1))
    need_sig = any(is_ours(m) for m in methods)
    need_mmr = any(m.startswith("qattn_mmr") for m in methods)
    PARA = {}
    if args.score_q != "orig" or "qattn_para_min" in methods:
        PARA = json.load(open(Path(__file__).resolve().parent / args.para_json))

    print(f"[load] {args.model} methods={methods} band={band} ratios={ratios}", flush=True)
    if args.device_map:
        pipe = hf_pipeline("kv-press-text-generation", model=args.model,
                           torch_dtype=torch.bfloat16,
                           model_kwargs={"attn_implementation": "eager",
                                         "device_map": args.device_map})
    else:
        pipe = hf_pipeline("kv-press-text-generation", model=args.model, device=args.device,
                           torch_dtype=torch.bfloat16, model_kwargs={"attn_implementation": "eager"})
    model, tok = pipe.model, pipe.tokenizer; model.eval()
    if args.stream_gen:                              # streaming eager for all generation prefill/decode (memory-safe at 31500)
        patch_eager(capture_eager)
    global PHI
    if "qattn_comb" in methods or need_mmr:
        from purified_mass import build_phi
        PHI = build_phi(model, tau=2.0).to(model.device)

    from datasets import load_dataset
    recs = []
    if out.exists():
        try:
            recs = json.load(open(out)).get("recs", [])
            print(f"[resume] {len(recs)} recs", flush=True)
        except Exception:
            recs = []
    done = {(r["task"], r["idx"], r["method"], r["ratio"]) for r in recs}
    t0 = time.time()

    for task in tasks:
        try:
            data = load_dataset("THUDM/LongBench", task, split="test", trust_remote_code=True)
        except Exception as e:
            print(f"  !! {task}: {e}", flush=True); continue
        metric = dataset2metric[task]; mnew = MAXNEW[task] + 20
        for si in range(args.doc_offset, min(args.docs_per_task, len(data))):
            s = data[si]
            ans = [g for g in (s.get("answers") or [""]) if str(g).strip()]
            if not ans:
                continue
            allc = s.get("all_classes")
            ctx = CTX_PREFIX[task].format(context=s["context"])
            if len(ctx) > args.max_ctx * 4:
                ctx = ctx[: args.max_ctx * 2] + ctx[-args.max_ctx * 2:]
            ques = Q_TEMPLATE[task].format(input=s.get("input", ""))
            if args.align_trunc:                     # LongBench-standard alignment: pre-middle-truncate ctx so total==max_ctx (same budget as snapkv_orig). Both scoring and pipe see this ctx
                qn_a = len(tok.encode(ques, add_special_tokens=False))
                bud_a = args.max_ctx - qn_a - 64
                cid_a = tok.encode(ctx, add_special_tokens=False)
                if len(cid_a) > bud_a:
                    ctx = tok.decode(cid_a[:bud_a // 2] + cid_a[-(bud_a - bud_a // 2):])
            q_score, q_partner = ques, None          # gate21: scoring question (generation always uses ques)
            if args.q_first:                     # Fig5 control: question at the very start of prefill — obs-window methods see only the ctx tail in their observation window.
                qn_f = len(tok.encode(ques, add_special_tokens=False))   # q_score (DSC scoring) keeps the original question = deferred semantics
                cid_f = tok.encode(ctx, add_special_tokens=False)
                bud_f = args.max_ctx - qn_f - 64
                if len(cid_f) > bud_f:
                    cid_f = cid_f[:bud_f // 2] + cid_f[-(bud_f - bud_f // 2):]
                ctx = ques + "\n" + tok.decode(cid_f)
                ques = ""
            if args.score_q != "orig" or "qattn_para_min" in methods:
                pr = PARA.get(f"{task}:{si}")
                if pr is None:
                    print(f"  !! {task}#{si}: paraphrase missing, skip", flush=True); continue
                if args.score_q == "para1":          # R1: score with q1, para_min partner is q2
                    q_score = Q_TEMPLATE[task].format(input=pr["q1"])
                    q_partner = Q_TEMPLATE[task].format(input=pr["q2"])
                else:                                # R0: score with the original question, para_min partner is q1
                    q_partner = Q_TEMPLATE[task].format(input=pr["q1"])

            sig = None
            # DSC family uses only attn_last → skip storing hidden states (memory/speed at 31500). Only qattn_comb needs hidden.
            attn_only = "qattn_comb" not in methods
            if need_sig and any((task, si, m, r) not in done for m in methods if is_ours(m) for r in ratios):
                sig = per_layer_signals(model, tok, ctx, q_score, ANS_PREFIX[task], args.max_ctx, phi=PHI,
                                        obs=any(m.startswith("snapkv_q") for m in methods), attn_only=attn_only,
                                        recv=("h2o_stream" in methods),
                                        recv_ph=("h2o_perhead" in methods))
                if "qattn_para_min" in methods:
                    sig_b = per_layer_signals(model, tok, ctx, q_partner, ANS_PREFIX[task], args.max_ctx,
                                              attn_only=True)
                    sig["attn_last_b"] = sig_b["attn_last"]
                if "qattn_qirs" in methods:
                    sig["qirs"] = qirs_score(model, tok, ctx, s.get("input", ""), args.max_ctx, band)
                if need_mmr:
                    sig["mmr_E"] = mmr_embed(model, tok, ctx, args.max_ctx, band, PHI)
                if any(m.startswith("qattn_sentunit") for m in methods):
                    from run_anchor_bench import context_ids
                    sig["sent_units"] = sent_units(tok, context_ids(tok, ctx, args.max_ctx))

            for method in methods:
                for cr in ratios:
                    if (task, si, method, cr) in done:
                        continue
                    press = make_press(method, cr, args.recent_frac, sig, band)
                    if args.stream_gen:              # per_layer_signals may have unpatched; re-patch (generation memory safety)
                        patch_eager(capture_eager)
                    p_ctx, p_q = ctx, ques
                    if method in ORIG_PREFILL:     # per the original papers: question at end of prefill (= observation window); ctx cedes room for the question
                        qn = len(tok.encode(ques, add_special_tokens=False))
                        cid = tok.encode(ctx, add_special_tokens=False)
                        bud = args.max_ctx - qn - 64
                        if len(cid) > bud:
                            cid = cid[:bud // 2] + cid[-(bud - bud // 2):]
                        p_ctx, p_q = tok.decode(cid) + "\n" + ques, ""
                    try:
                        pred = pipe(p_ctx, question=p_q, answer_prefix=ANS_PREFIX[task], press=press,
                                    max_new_tokens=mnew, max_context_length=args.max_ctx)["answer"]
                    except Exception as e:
                        print(f"  !! {task}#{si} {method} cr={cr}: {type(e).__name__}: {e}", flush=True)
                        torch.cuda.empty_cache(); continue
                    sc = max(metric(pred.lstrip(), g, all_classes=allc) for g in ans)
                    rec = dict(task=task, idx=si, method=method, ratio=cr, score=sc)
                    if method.startswith("qattn_adaptive") and LAST_KEEP_FRAC is not None:
                        rec["keep_frac"] = LAST_KEEP_FRAC
                    if args.save_pred:
                        rec["pred"] = pred[:4000]
                    recs.append(rec)
            if si % 5 == 0:
                json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
                print(f"  [{task}#{si}] t={time.time()-t0:.0f}s recs={len(recs)}", flush=True)
        json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
        print(f"[task done] {task} t={time.time()-t0:.0f}s", flush=True)

    json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
    print(f"\n[done] {time.time()-t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
