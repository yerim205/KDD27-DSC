#!/usr/bin/env python
"""
Step 2 (v1) — LW-H2O evolved variant: late-layer centered-semantic (core) + attention (auxiliary) + Band-A recency.

Design rationale (layer_sweep.py, FINDINGS_layer_sweep):
  - Supporting-token observability concentrates in the late-layer band (L20-34); in L0-19 all query signals are dead (≈0.5).
  - Centering (anisotropy removal) only helps at L24+ (harmless to counterproductive below).
  - attention (attn_last) and centered-rep (qrel_aniso) are both semantic observation paths; attention is slightly stronger.

Framing (user-confirmed): stay semantic. core = centered-representation semantic (what SnapKV does not do = novelty),
  attention = auxiliary (semantic observation unaffected by anisotropy). Band-A = recency (structural signal where semantics die).

per-layer score (higher = keep):
  Band-A (l < L_LO)        : position ramp (recency; keep the tail)   ← purely structural, not SnapKV
  SEM-band (l >= L_LO)     : rank(qrel_center_l) + lam * rank(attn_last_l)
                             qrel_center = centered(l>=CENTER_MIN) else raw
sink/recent protection is applied uniformly by PrecomputedScorePress.

Ablation (isolating the three contributions):
  lwh2o        = all of the above (v1)
  lw_noattn    = lam=0            → isolates the auxiliary attention contribution
  lw_noband    = combine all layers → isolates the layer-focus (Band-A recency) contribution
  lw_nocenter  = always raw qrel  → isolates the centering contribution
Baselines: full / snapkv (= the one to beat) / qrel_aniso (our previous method) / qattn (pure attention).

Output: results/attention_signals.json / .txt
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

BASELINE_EXP = Path(os.environ.get("BASELINE_EXP_ROOT", str(Path(__file__).resolve().parents[1])))
KVPRESS = BASELINE_EXP / "kvpress-main"
sys.path.insert(0, str(KVPRESS))
sys.path.insert(0, str(KVPRESS / "evaluation" / "benchmarks" / "longbench"))
PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import pipeline as hf_pipeline                            # noqa: E402
from kvpress import RandomPress, SnapKVPress                               # noqa: E402
from calculate_metrics import dataset2metric                              # noqa: E402
from h2o_press import H2OPress                                            # noqa: E402
from precomputed_press import PrecomputedScorePress                            # noqa: E402
from longbench_protocol import (                                          # noqa: E402
    context_ids, CTX_PREFIX, Q_TEMPLATE, ANS_PREFIX, MAXNEW,
)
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

REASONING = ["2wikimqa", "hotpotqa", "musique"]
OTHER = ["multifieldqa_en"]
LW = ["lwh2o", "lw_noattn", "lw_noband", "lw_nocenter"]
OURS_RAW = ["qrel_aniso", "qattn"]     # single-signal baselines (scores injected directly per layer)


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


def build_lw_scores(sig, variant, L_LO, CENTER_MIN, lam):
    """Banded combination → layer_scores dict {l: (1,Sctx)}."""
    NL, Sctx = sig["NL"], sig["Sctx"]
    pos_ramp = (torch.arange(Sctx).float() / max(Sctx - 1, 1))    # recency (keep the tail)
    band_all = (variant == "lw_noband")
    use_attn = (variant != "lw_noattn")
    force_raw = (variant == "lw_nocenter")
    scores = {}
    for l in range(NL):
        if (l < L_LO) and not band_all:
            scores[l] = pos_ramp.unsqueeze(0).clone()
            continue
        base = sig["qrel_raw"][l] if (force_raw or l < CENTER_MIN) else sig["qrel_aniso"][l]
        comb = rank_norm(base)
        if use_attn:
            comb = comb + lam * rank_norm(sig["attn_last"][l])
        scores[l] = comb.unsqueeze(0)
    return scores


def make_press(name, cr, recent_frac, sig, L_LO, CENTER_MIN, lam):
    if name == "full":
        return None
    if name == "random":
        return RandomPress(compression_ratio=cr)
    if name == "snapkv":
        return SnapKVPress(compression_ratio=cr)
    if name == "h2o":
        return H2OPress(compression_ratio=cr)
    if name in OURS_RAW:
        key = "qrel_aniso" if name == "qrel_aniso" else "attn_last"
        ls = {l: sig[key][l].unsqueeze(0) for l in range(sig["NL"])}
        return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
    if name in LW:
        ls = build_lw_scores(sig, name, L_LO, CENTER_MIN, lam)
        return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tasks", default=",".join(REASONING + OTHER))
    ap.add_argument("--methods", default="full,snapkv,qrel_aniso,qattn,lwh2o,lw_noattn,lw_noband,lw_nocenter")
    ap.add_argument("--ratios", default="0.5,0.7,0.9")
    ap.add_argument("--docs_per_task", type=int, default=20)
    ap.add_argument("--max_ctx", type=int, default=8000)
    ap.add_argument("--recent_frac", type=float, default=0.25)
    ap.add_argument("--L_LO", type=int, default=20, help="Band-A boundary (layers below use recency)")
    ap.add_argument("--CENTER_MIN", type=int, default=24, help="apply centering only at layers >= this")
    ap.add_argument("--lam", type=float, default=1.0, help="auxiliary attention weight")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results/attention_signals.json")
    args = ap.parse_args()

    HERE = Path(__file__).resolve().parent
    out = HERE / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in args.tasks.split(",") if t]
    methods = args.methods.split(",")
    ratios = [float(x) for x in args.ratios.split(",")]
    need_sig = any(m in (LW + OURS_RAW) for m in methods)
    # eager attention required to compute our signals (incl. attention capture)
    attn_impl = "eager"

    print(f"[load] {args.model} attn={attn_impl} methods={methods} ratios={ratios} "
          f"L_LO={args.L_LO} CENTER_MIN={args.CENTER_MIN} lam={args.lam}", flush=True)
    pipe = hf_pipeline("kv-press-text-generation", model=args.model, device=args.device,
                       torch_dtype=torch.bfloat16, model_kwargs={"attn_implementation": attn_impl})
    model, tok = pipe.model, pipe.tokenizer; model.eval()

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
        for si in range(min(args.docs_per_task, len(data))):
            s = data[si]
            ans = [g for g in (s.get("answers") or [""]) if str(g).strip()]
            if not ans:
                continue
            allc = s.get("all_classes")
            ctx = CTX_PREFIX[task].format(context=s["context"])
            if len(ctx) > args.max_ctx * 4:
                ctx = ctx[: args.max_ctx * 2] + ctx[-args.max_ctx * 2:]
            ques = Q_TEMPLATE[task].format(input=s.get("input", ""))

            sig = None
            if need_sig and any((task, si, m, r) not in done for m in (LW + OURS_RAW) if m in methods for r in ratios):
                sig = per_layer_signals(model, tok, ctx, ques, ANS_PREFIX[task], args.max_ctx)

            for method in methods:
                for cr in ratios:
                    if (task, si, method, cr) in done:
                        continue
                    press = make_press(method, cr, args.recent_frac, sig, args.L_LO, args.CENTER_MIN, args.lam)
                    try:
                        pred = pipe(ctx, question=ques, answer_prefix=ANS_PREFIX[task], press=press,
                                    max_new_tokens=mnew, max_context_length=args.max_ctx)["answer"]
                    except Exception as e:
                        print(f"  !! {task}#{si} {method} cr={cr}: {type(e).__name__}: {e}", flush=True)
                        torch.cuda.empty_cache(); continue
                    sc = max(metric(pred.lstrip(), g, all_classes=allc) for g in ans)
                    recs.append(dict(task=task, idx=si, method=method, ratio=cr, score=sc))
            if si % 5 == 0:
                json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
                print(f"  [{task}#{si}] t={time.time()-t0:.0f}s recs={len(recs)}", flush=True)
        json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
        print(f"[task done] {task} t={time.time()-t0:.0f}s", flush=True)

    # ---- report ----
    def agg(rs):
        d = defaultdict(list)
        for r in rs:
            d[(r["method"], r["ratio"])].append(r["score"])
        return {k: 100 * np.mean(v) for k, v in d.items()}
    def table(title, rs):
        A = agg(rs)
        L = [f"\n== {title} (F1x100) =="]
        L.append(f"{'method':<12}" + "".join(f"keep{int((1-r)*100):>3d}%".rjust(9) for r in ratios))
        for m in methods:
            L.append(f"{m:<12}" + "".join(f"{A.get((m,r),float('nan')):>8.1f} " for r in ratios))
        return "\n".join(L)

    rea = [r for r in recs if r["task"] in REASONING]
    rep = [f"Gate3 v1 — LW-H2O evolved variant. L_LO={args.L_LO} CENTER_MIN={args.CENTER_MIN} lam={args.lam} recent_frac={args.recent_frac}",
           table("REASONING (2wiki/hotpot/musique)", rea)]
    for task in tasks:
        rep.append(table(task, [r for r in recs if r["task"] == task]))
    rep += ["",
            "[ablation] lwh2o vs lw_noattn=attention aux / vs lw_noband=layer-focus / vs lw_nocenter=centering.",
            "[key] v1 holds if lwh2o beats snapkv on hotpot and exceeds it on the reasoning aggregate.",
            "        each ablation must score below lwh2o to prove the three contributions are isolated."]
    txt = "\n".join(rep); print(txt, flush=True)
    (out.with_suffix(".txt")).write_text(txt)
    json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
    print(f"\n[done] {time.time()-t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
