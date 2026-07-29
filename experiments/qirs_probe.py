#!/usr/bin/env python
"""QIRS (Question-Induced Representation Shift) — a semantic computation signal that uses no attention weights.

Intuition: a multi-hop intermediate token may never be attended to directly by the readout
(attention blind spot), yet conditioning on the question changes how the token is processed
internally (its representation) — computation routes through it. That modulation amount =
query-relevance accumulated through the whole network.

Computation (designed to block confounds):
  seq_q = [question prefix ⊕ ctx],  seq_r = [generic-question prefix of equal token length ⊕ ctx]
  (equal length, identical positions → RoPE positional effects, anisotropy, and generic prefix
   effects cancel as common mode)
  qirs_cos_i = mean_{L∈band} rank(1 − cos(h_i^{(L)}(seq_q), h_i^{(L)}(seq_r)))   ← primary (pre-registered)
  qirs_abs   = ‖Δh‖,  qirs_rel = ‖Δh‖/‖h_r‖                                       ← exploratory (reference only)

Pre-registered decision rule (same criteria as PSM; decided on primary=qirs_cos only):
  (a) standalone AUC ≥ s(bandmean attn)          — informational only (not expected)
  (b) complementarity: AUC restricted to bottom-50% attn, CI>0.5 & missed-recall CI>0.2
  (c) combined ΔAUC (rank(s)+rank(qirs_cos) − s) significantly positive
  Pass (b) or (c) → proceed to F1 gate (gate11). PSM lesson: AUC pass ≠ F1 transfer; final call is F1.
Harness: hotpot bridge40+comp15. Output: results/qirs_probe.txt / .json
"""
import json, re, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kvpress-main"))
from transformers import AutoModelForCausalLM, AutoTokenizer                # noqa: E402
from datasets import load_dataset                                          # noqa: E402
from hotpot_oracle import build_hotpot_prompt                             # noqa: E402
from oracle_align import auc                                               # noqa: E402
from hotpot_support_align import boot_ci                                   # noqa: E402
from axis2_bridge_prop import band_signals, rank_norm                     # noqa: E402

BAND = list(range(23, 29))
GENERIC_Q = "What is this passage generally about?"


def make_prefixes(tok, question):
    """Build question-specific/generic prefixes of equal token length (pad the shorter one at the front with a filler)."""
    tmpl = "Question: {q}\nRead the context with this question in mind.\nContext:\n"
    qp = tok.encode(tmpl.format(q=question), add_special_tokens=False)
    rp = tok.encode(tmpl.format(q=GENERIC_Q), add_special_tokens=False)
    fill = tok.encode(" .", add_special_tokens=False)[-1]
    while len(rp) < len(qp):
        rp.insert(0, fill)
    while len(qp) < len(rp):
        qp.insert(0, fill)
    return qp, rp


@torch.no_grad()
def qirs_signals(model, tok, question, ctx_ids, rel_idx):
    """Two-forward difference: per band layer (1−cos), ‖Δ‖, ‖Δ‖/‖h_r‖ → rank-mean."""
    dev = model.device
    qp, rp = make_prefixes(tok, question)
    P = len(qp)
    xq = torch.tensor(qp + list(ctx_ids))[None].to(dev)
    xr = torch.tensor(rp + list(ctx_ids))[None].to(dev)
    oq = model(xq, use_cache=False, output_hidden_states=True)
    hs_q = [oq.hidden_states[L + 1][0, P:].float() for L in BAND]
    del oq; torch.cuda.empty_cache()
    orr = model(xr, use_cache=False, output_hidden_states=True)
    hs_r = [orr.hidden_states[L + 1][0, P:].float() for L in BAND]
    del orr; torch.cuda.empty_cache()
    cos_l, abs_l, rel_l = [], [], []
    for Hq, Hr in zip(hs_q, hs_r):
        d = Hq - Hr
        cos_l.append(rank_norm((1.0 - F.cosine_similarity(Hq, Hr, dim=-1)).cpu().numpy()[rel_idx]))
        a = d.norm(dim=-1).cpu().numpy()[rel_idx]
        abs_l.append(rank_norm(a))
        rel_l.append(rank_norm(a / (Hr.norm(dim=-1).cpu().numpy()[rel_idx] + 1e-6)))
    return dict(qirs_cos=np.mean(cos_l, 0), qirs_abs=np.mean(abs_l, 0), qirs_rel=np.mean(rel_l, 0))


def recall_at(score, posmask, frac=0.2):
    K = max(int(len(score) * frac), 1)
    return posmask[np.argsort(-score)[:K]].sum() / max(posmask.sum(), 1)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n_bridge", type=int, default=40)
    ap.add_argument("--n_comparison", type=int, default=15)
    ap.add_argument("--max_ctx_tok", type=int, default=1500)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager").to(args.device).eval()
    data = load_dataset("hotpot_qa", "distractor", split="validation", trust_remote_code=True)

    SIG = ["s", "qirs_cos", "qirs_abs", "qirs_rel", "comb"]
    cells = {v: {"bridge": [], "comparison": []} for v in SIG}
    comp_low = {v: {"bridge": [], "comparison": []} for v in ["qirs_cos", "qirs_abs", "qirs_rel"]}
    missed_rec = {v: {"bridge": [], "comparison": []} for v in ["qirs_cos"]}
    delta_comb = {"bridge": [], "comparison": []}
    nb = nc = 0
    for idx in range(len(data)):
        if nb >= args.n_bridge and nc >= args.n_comparison:
            break
        ex = data[idx]; typ = ex.get("type"); gold = str(ex["answer"]).strip()
        if typ not in ("bridge", "comparison") or not gold:
            continue
        if (typ == "bridge" and nb >= args.n_bridge) or (typ == "comparison" and nc >= args.n_comparison):
            continue
        templated, prompt_ids, offsets, ctx_base, body, sent_spans, titles = build_hotpot_prompt(tok, ex)
        ctx_idx = [i for i, (a, b) in enumerate(offsets) if b > a and ctx_base <= a < ctx_base + len(body)]
        if not (30 <= len(ctx_idx) <= args.max_ctx_tok):
            continue
        pos = {i: j for j, i in enumerate(ctx_idx)}; n = len(ctx_idx)
        sf = set(zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"]))
        sup = np.zeros(n, bool)
        for (pi, si, cs, ce) in sent_spans:
            if (titles[pi], si) in sf:
                for i in ctx_idx:
                    if cs <= offsets[i][0] - ctx_base < ce:
                        sup[pos[i]] = True
        ans = np.zeros(n, bool)
        if gold.lower() not in ("yes", "no"):
            for m in re.finditer(re.escape(gold), body, re.IGNORECASE):
                for i in ctx_idx:
                    if m.start() <= offsets[i][0] - ctx_base < m.end():
                        ans[pos[i]] = True
        supNA = sup & ~ans
        if supNA.sum() < 2:
            continue
        # s: baseline bandmean attention (templated prompt, readout row)
        s, _ = band_signals(model, prompt_ids, ctx_idx)
        # qirs: extract context block (assumes contiguous span; aligned via rel_idx)
        lo, hi = min(ctx_idx), max(ctx_idx)
        ctx_ids = prompt_ids[0, lo:hi + 1].tolist()
        rel_idx = np.array(ctx_idx) - lo
        sig = qirs_signals(model, tok, ex["question"], ctx_ids, rel_idx)
        sig["s"] = s
        sig["comb"] = rank_norm(s) + rank_norm(sig["qirs_cos"])
        sel = supNA | (~sup & ~ans); lab = supNA[sel]
        for v in SIG:
            cells[v][typ].append(auc(sig[v][sel], lab))
        delta_comb[typ].append(auc(sig["comb"][sel], lab) - auc(sig["s"][sel], lab))
        low = sig["s"] < np.median(sig["s"])
        sel_low = sel & low
        if supNA[sel_low].sum() >= 1 and (~supNA & sel_low).sum() >= 1:
            for v in comp_low:
                comp_low[v][typ].append(auc(sig[v][sel_low], supNA[sel_low]))
        K = max(int(n * 0.2), 1)
        s_top = set(np.argsort(-sig["s"])[:K].tolist())
        missed = [j for j in np.where(supNA)[0] if j not in s_top]
        if missed:
            m_top = set(np.argsort(-sig["qirs_cos"])[:K].tolist())
            missed_rec["qirs_cos"][typ].append(sum(1 for j in missed if j in m_top) / len(missed))
        nb += typ == "bridge"; nc += typ == "comparison"
        if (nb + nc) % 10 == 0:
            print(f"  bridge={nb} comparison={nc}", flush=True)

    def fmt(vals, ref=0.5):
        m, lo, hi, ne = boot_ci(vals)
        sg = "*" if (not np.isnan(lo) and (lo > ref or hi < ref)) else " "
        return f"{m:.3f} [{lo:.3f},{hi:.3f}]{sg}"
    L = [f"QIRS gate — question-induced representation shift (no attention weights). bridge={nb} comparison={nc}, band={BAND}",
         "primary=qirs_cos (pre-registered). Equal-length generic-question prefix cancels position/anisotropy/prefix effects.",
         "", "== Standalone AUC (supporting, answer-excluded vs non) ==",
         f"{'signal':<10} {'bridge':^24} {'comparison':^24}"]
    for v in SIG:
        L.append(f"{v:<10} {fmt(cells[v]['bridge']):^24} {fmt(cells[v]['comparison']):^24}")
    L += ["", "== Complementarity 1: AUC restricted to bottom-50% attn =="]
    for v in comp_low:
        L.append(f"{v:<10} {fmt(comp_low[v]['bridge']):^24} {fmt(comp_low[v]['comparison']):^24}")
    L += ["", "== Complementarity 2: qirs_cos@20% recall of supporting tokens missed by s@20% (random≈0.2) =="]
    b = boot_ci(missed_rec["qirs_cos"]["bridge"]); c = boot_ci(missed_rec["qirs_cos"]["comparison"])
    sb = "*" if (not np.isnan(b[1]) and b[1] > 0.2) else " "
    sc = "*" if (not np.isnan(c[1]) and c[1] > 0.2) else " "
    L.append(f"qirs_cos   bridge {b[0]:.3f} [{b[1]:.3f},{b[2]:.3f}]{sb}   comp {c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}]{sc}")
    L += ["", "== Combined ΔAUC: (rank(s)+rank(qirs_cos)) − s (paired) =="]
    for t in ["bridge", "comparison"]:
        m, lo, hi, ne = boot_ci(delta_comb[t])
        sg = "*" if (not np.isnan(lo) and (lo > 0 or hi < 0)) else " "
        L.append(f"{t:<12} Δ={m:+.3f} [{lo:+.3f},{hi:+.3f}]{sg} n={ne}")
    txt = "\n".join(L); print("\n" + txt, flush=True)
    (HERE / "results/qirs_probe.txt").write_text(txt)
    json.dump({"n_bridge": nb, "n_comparison": nc,
               "auc": {v: {t: list(boot_ci(cells[v][t])) for t in ["bridge", "comparison"]} for v in SIG}},
              open(HERE / "results/qirs_probe.json", "w"), indent=2, default=float)
    print("\n[done]", flush=True)


if __name__ == "__main__":
    main()
