#!/usr/bin/env python
"""Purified Semantic Mass — "attention이 아니라 내용으로 잡는다" (교수님 해석2 정면 답).

Φ = unembedding 스펙트럼의 edge(고빈도 오염 subspace) 제거 투영 (EmbedFilter식, τ=기본2):
  W_U^T W_U = V Σ² V^T (4096², eigh) → log σ가 평균±τ·std 밖인 edge 방향 제거: Φ = I − Σ_edge v v^T.
신호 (semantic band L∈AutoBand-계열 [23..28], rank-mean):
  mass       = ‖Φ h_i‖                      (정화된 의미 내용의 질량 — attention 불사용)
  align      = cos(Φh_i, Φh_readout)         (정화 표현의 질문 정렬)
  align_mass = align × mass
  raw_norm   = ‖h_i‖                         (정화 없는 대조 — 정화 효과 격리)
  s          = bandmean attention            (현 method baseline)

★사전 등록 판정 기준 (소표본 함정 방지):
  성공 = (a) align_mass/mass 단독 bridge AUC가 s(≈0.77) 근접 이상, 또는
         (b) 상보성: attention 하위 50% 토큰 내 제한 AUC(m, sup)가 CI로 0.5 배제 + missed-recall이
             random(≈0.2) 대비 유의 상승, 또는 (c) 결합 rank(s)+rank(m)의 ΔAUC 유의 양수.
  실패 = 셋 다 아님 → 즉시 닫고 "표현 정화 3중(centering→whitening→스펙트럼) 검증 완료" negative 수록.
하네스: hotpot bridge40+comp15 (axis2 재활용). 출력: results/purified_mass.txt / .json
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

BAND = list(range(23, 29))


def rank_norm(x):
    o = np.argsort(np.argsort(x))
    return o / max(len(x) - 1, 1)


@torch.no_grad()
def build_phi(model, tau):
    """unembedding 스펙트럼 edge 제거 투영 Φ (d×d)."""
    W = model.lm_head.weight.detach().float()          # (V, d)
    G = W.T @ W                                        # (d, d)
    evals, V = torch.linalg.eigh(G)                    # 오름차순
    sv = torch.sqrt(evals.clamp_min(1e-12))
    ls = torch.log(sv)
    mu, sd = ls.mean(), ls.std()
    edge = (ls < mu - tau * sd) | (ls > mu + tau * sd)
    Vd = V[:, edge]                                    # (d, n_edge)
    Phi = torch.eye(G.shape[0], device=G.device) - Vd @ Vd.T
    print(f"[Phi] d={G.shape[0]} edge_removed={int(edge.sum())} (tau={tau})", flush=True)
    return Phi


@torch.no_grad()
def signals(model, prompt_ids, ctx_idx, Phi):
    dev = model.device
    out = model(input_ids=prompt_ids.to(dev), use_cache=False,
                output_attentions=True, output_hidden_states=True)
    plen = prompt_ids.shape[1]
    ci = torch.tensor(ctx_idx, device=dev)
    n = len(ctx_idx)
    s_l, mass_l, align_l, am_l, raw_l = [], [], [], [], []
    for L in BAND:
        A = out.attentions[L][0].float().mean(0)
        s_l.append(rank_norm(A[plen - 1].index_select(0, ci).cpu().numpy()))
        H = out.hidden_states[L + 1][0].float()
        Hc = H.index_select(0, ci); hr = H[plen - 1]
        Hp = Hc @ Phi; hrp = hr @ Phi
        m = Hp.norm(dim=-1)
        al = F.normalize(Hp, dim=-1) @ F.normalize(hrp, dim=-1)
        mass_l.append(rank_norm(m.cpu().numpy()))
        align_l.append(rank_norm(al.cpu().numpy()))
        am_l.append(rank_norm((al * m).cpu().numpy()))
        raw_l.append(rank_norm(Hc.norm(dim=-1).cpu().numpy()))
    del out; torch.cuda.empty_cache()
    return dict(s=np.mean(s_l, 0), mass=np.mean(mass_l, 0), align=np.mean(align_l, 0),
                align_mass=np.mean(am_l, 0), raw_norm=np.mean(raw_l, 0))


def recall_at(score, posmask, frac=0.2):
    K = max(int(len(score) * frac), 1)
    top = np.argsort(-score)[:K]
    return posmask[top].sum() / max(posmask.sum(), 1)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--n_bridge", type=int, default=40)
    ap.add_argument("--n_comparison", type=int, default=15)
    ap.add_argument("--max_ctx_tok", type=int, default=1500)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager").to(args.device).eval()
    Phi = build_phi(model, args.tau).to(args.device)
    data = load_dataset("hotpot_qa", "distractor", split="validation", trust_remote_code=True)

    SIG = ["s", "mass", "align", "align_mass", "raw_norm", "comb"]
    cells = {v: {"bridge": [], "comparison": []} for v in SIG}          # AUC(supNA vs non)
    comp_low = {v: {"bridge": [], "comparison": []} for v in ["mass", "align_mass", "raw_norm"]}  # 제한 AUC(s 하위50%)
    missed_rec = {v: {"bridge": [], "comparison": []} for v in ["mass", "align_mass"]}            # missed-recall
    delta_comb = {"bridge": [], "comparison": []}                        # AUC(comb)−AUC(s) paired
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
        sig = signals(model, prompt_ids, ctx_idx, Phi)
        sig["comb"] = rank_norm(sig["s"]) + rank_norm(sig["align_mass"])
        sel = supNA | (~sup & ~ans); lab = supNA[sel]
        for v in SIG:
            cells[v][typ].append(auc(sig[v][sel], lab))
        delta_comb[typ].append(auc(sig["comb"][sel], lab) - auc(sig["s"][sel], lab))
        # 상보성 1: attention 하위 50% 토큰 내 제한 AUC
        low = sig["s"] < np.median(sig["s"])
        sel_low = sel & low
        if supNA[sel_low].sum() >= 1 and (~supNA & sel_low).sum() >= 1:
            for v in ["mass", "align_mass", "raw_norm"]:
                comp_low[v][typ].append(auc(sig[v][sel_low], supNA[sel_low]))
        # 상보성 2: s top-20%가 놓친 supporting을 m top-20%가 잡는 비율
        K = max(int(n * 0.2), 1)
        s_top = set(np.argsort(-sig["s"])[:K].tolist())
        missed = [j for j in np.where(supNA)[0] if j not in s_top]
        if missed:
            for v in ["mass", "align_mass"]:
                m_top = set(np.argsort(-sig[v])[:K].tolist())
                missed_rec[v][typ].append(sum(1 for j in missed if j in m_top) / len(missed))
        nb += typ == "bridge"; nc += typ == "comparison"
        if (nb + nc) % 10 == 0:
            print(f"  bridge={nb} comparison={nc}", flush=True)

    def fmt(vals):
        m, lo, hi, ne = boot_ci(vals)
        sg = "*" if (not np.isnan(lo) and (lo > 0.5 or hi < 0.5)) else " "
        return f"{m:.3f} [{lo:.3f},{hi:.3f}]{sg}"
    L = [f"Purified Semantic Mass — tau={args.tau}, band={BAND}. bridge={nb} comparison={nc}",
         "판정(사전등록): (a)단독 AUC≈s 이상 (b)제한AUC(s하위50%)>0.5유의+missed-recall>0.2유의 (c)결합Δ유의+ 중 하나.",
         "", "== 단독 AUC (supporting 답제외 vs non) ==",
         f"{'signal':<12} {'bridge':^24} {'comparison':^24}"]
    out = {}
    for v in SIG:
        out[v] = {t: dict(zip(["auc", "lo", "hi", "n"], boot_ci(cells[v][t]))) for t in ["bridge", "comparison"]}
        L.append(f"{v:<12} {fmt(cells[v]['bridge']):^24} {fmt(cells[v]['comparison']):^24}")
    L += ["", "== 상보성 1: attention 하위 50% 토큰 내 제한 AUC (0.5 배제 = attention 사각지대 관측) =="]
    for v in ["mass", "align_mass", "raw_norm"]:
        L.append(f"{v:<12} {fmt(comp_low[v]['bridge']):^24} {fmt(comp_low[v]['comparison']):^24}")
    L += ["", "== 상보성 2: s@20%가 놓친 supporting의 m@20% recall (random≈0.2) =="]
    for v in ["mass", "align_mass"]:
        b = boot_ci(missed_rec[v]["bridge"]); c = boot_ci(missed_rec[v]["comparison"])
        sb = "*" if (not np.isnan(b[1]) and b[1] > 0.2) else " "
        sc = "*" if (not np.isnan(c[1]) and c[1] > 0.2) else " "
        L.append(f"{v:<12} bridge {b[0]:.3f} [{b[1]:.3f},{b[2]:.3f}]{sb}   comp {c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}]{sc}")
    L += ["", "== 결합 ΔAUC: (rank(s)+rank(align_mass)) − s  (paired, 양수+CI0배제=상한 돌파) =="]
    for t in ["bridge", "comparison"]:
        m, lo, hi, ne = boot_ci(delta_comb[t])
        sg = "*" if (not np.isnan(lo) and (lo > 0 or hi < 0)) else " "
        L.append(f"{t:<12} Δ={m:+.3f} [{lo:+.3f},{hi:+.3f}]{sg} n={ne}")
    txt = "\n".join(L); print("\n" + txt, flush=True)
    (HERE / "results/purified_mass.txt").write_text(txt)
    json.dump({"n_bridge": nb, "n_comparison": nc, "tau": args.tau, "auc": out},
              open(HERE / "results/purified_mass.json", "w"), indent=2, default=float)
    print("\n[done]", flush=True)


if __name__ == "__main__":
    main()
