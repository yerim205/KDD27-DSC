#!/usr/bin/env python
"""실험 1 (go/no-go) — semantic layer 집중이 전층 qattn을 F1으로 이기나? = layer-선택 novelty의 생사.

step1 sweep: supporting은 surface층(L0-19) attn_last AUC~0.5 노이즈, semantic band(L23-28)서만 관측.
가설: 각 layer가 '자기 attention'으로 축출하면 surface층은 노이즈로 evict. semantic band의 합의를 전 layer에
     쓰면(=신뢰 가능한 층의 판단으로 축출) 낫다.

methods (query-conditioned, per-layer PrecomputedScorePress, recent_frac/sink 공통):
  snapkv / full                                      ← baseline
  qattn_perlayer = 각 layer가 자기 attn_last[l]        ← '전층'(gate3/4의 qattn)
  qattn_bandmean = 전 layer를 mean_{L∈band} rank(attn_last[L]) 로  ← 'semantic layer 집중'
  qattn_bandmin  = min_{L∈band} rank(attn_last[L])    ← 'layer 일관성 필터'(모든 band층서 높아야)

핵심 대비(paired CI):
  bandmean − perlayer  = layer 선택 기여 (novelty 생사. 유의+ 여야)
  bandmin  − bandmean  = 일관성 필터 기여
  bandmean − snapkv    = SOTA 우위가 layer 축에서 오나
출력: results/gate5_layerfocus.json / .txt
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

BASELINE_EXP = Path(os.environ.get("BASELINE_EXP_ROOT", str(Path(__file__).resolve().parents[1])))
KVPRESS = BASELINE_EXP / "kvpress-main"
sys.path.insert(0, str(KVPRESS))
sys.path.insert(0, str(KVPRESS / "evaluation" / "benchmarks" / "longbench"))
PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PARENT)); sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import pipeline as hf_pipeline                            # noqa: E402
from kvpress import SnapKVPress                                             # noqa: E402
from calculate_metrics import dataset2metric                              # noqa: E402
from fisher_press import PrecomputedScorePress                            # noqa: E402
from run_longbench_full import CTX_PREFIX, Q_TEMPLATE, ANS_PREFIX, MAXNEW  # noqa: E402
from gate3_lwh2o import per_layer_signals, rank_norm, patch_eager, capture_eager  # noqa: E402

TASKS = ["qasper", "2wikimqa", "hotpotqa", "musique", "multifieldqa_en"]
OURS = ["qattn_perlayer", "qattn_bandmean", "qattn_bandmin", "qattn_wl", "qattn_autoband", "qattn_comb", "qattn_qirs",
        "snapkv_q", "qattn_bandmean_pool", "snapkv_q_band", "qattn_autoband_pool",
        "qattn_para_min", "qattn_bandmean_pool_raw"]  # snapkv_q*/pool = 통제/분해, para_min = gate21, _raw = Table4 rank-norm 제거 arm
LAST_KEEP_FRAC = None                                # gate22: adaptive가 방금 쓴 per-doc keep_frac
N_SINK = 4                                           # 20260710: keep-set sink 강제 보존 수 (bandmean_pool 계열에만 적용, --n_sink)
POOL_K = 7                                           # 20260711 Fig5c: bandmean_pool 계열 pooling 폭(홀수, --pool_k). 7=검증 기본
BASELINES = ["h2o", "streaming", "knorm", "expected_attention", "tova", "pyramidkv", "adakv", "criticalkv"]
# 원논문 세팅(질문이 프리필 끝 = 관측창 안) 이 필요한 obs-window 계열 — snapkv_orig와 동일한 ctx 변환 적용
ORIG_PREFILL = {"snapkv_orig", "pyramidkv", "adakv", "criticalkv", "chunkkv_orig"}
WL = None                                       # 축1 w(L) 가중치 (main에서 로드)
AUTOBAND = None                                 # 축1 sens top-6 layer (이산 auto-band)
PHI = None                                      # PSM: 스펙트럼 정화 투영 (qattn_comb/mmr용, main에서 생성)


def is_ours(name):
    """mmr/sentunit/adaptive 변형은 파라미터를 이름에 인코딩: qattn_mmr:{lam}:{gate}[:raw],
    qattn_sentunit:{max|mean}, qattn_adaptive:{tau}"""
    return (name in OURS or name.startswith("qattn_mmr") or name.startswith("qattn_sentunit")
            or name.startswith("qattn_adaptive") or name in ("h2o_stream", "h2o_perhead"))


def sent_units(tok, cids, max_len=80):
    """문장/절 경계의 토큰 수준 계산(구두점·개행, 언어 구조 — attention 불사용). 단위 상한 80tok."""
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
    """QIRS: 특정질문 vs 동일길이 generic-질문 프리픽스 하의 band 표현 차분(1−cos), rank-mean → (Sctx,)."""
    import torch.nn.functional as Fn
    from run_anchor_bench import context_ids
    from qirs_gate import make_prefixes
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
    """MMR 중복판정 공간: band mean-pool hidden → L2-norm (raw / Φ-정화 둘 다) — (Sctx, d)."""
    import torch.nn.functional as Fn
    from run_anchor_bench import context_ids
    dev = model.device
    ids = context_ids(tok, ctx, max_ctx)[None].to(dev)
    o = model(ids, use_cache=False, output_hidden_states=True)
    H = torch.stack([o.hidden_states[L + 1][0].float() for L in band]).mean(0)
    del o; torch.cuda.empty_cache()
    return dict(raw=Fn.normalize(H, dim=-1), psm=Fn.normalize(H @ phi, dim=-1))


def mmr_scores(s, E, lam, gate, cr, recent_frac, n_sink=4):
    """greedy 한계효용 선택: argmax_i s_i − λ·max_{j∈kept} cos(E_i,E_j).
    kept 초기집합 = press가 강제 보존하는 sink+recent(예산비례) → 이미 커버된 정보의 중복부터 벌점.
    gate>0이면 |i−j|≤gate 인접쌍은 벌점 제외(문구 연속성 보존, 원거리 중복만 벌점).
    반환: 선택순서 인코딩 점수 (선택분 10+역순위 ≫ 미선택분 base<1) → press top-k = greedy 해."""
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
    if name in ("snapkv", "snapkv_orig"):       # snapkv_orig: 원논문 세팅(질문을 압축 프리필에 포함, 루프에서 처리)
        return SnapKVPress(compression_ratio=cr)
    if name in ("chunkkv", "chunkkv_orig"):      # ChunkKV: SnapKV 점수를 청크(20) 단위로 — kvpress 내장, 메모리 안전
        from kvpress import ChunkKVPress                    # _orig = 질문-포함 prefill(공정성 재실행)
        return ChunkKVPress(SnapKVPress(compression_ratio=cr), chunk_length=20)
    if name == "adakv":                          # AdaKV(2024): SnapKV 점수 + per-head 적응 예산
        from kvpress import AdaKVPress
        return AdaKVPress(SnapKVPress(compression_ratio=cr))
    if name == "criticalkv":                     # CriticalKV(2025): value-norm 보정 2-stage 선택
        from kvpress import CriticalKVPress
        return CriticalKVPress(SnapKVPress(compression_ratio=cr))
    if name in BASELINES:                       # gate15 baseline 스위트 (kvpress 내장 + gate2 H2O)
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
        if name == "h2o_stream":               # H2O(내 파이프라인): per-layer 누적 attention(recv) heavy-hitter + recent 50%
            ls = {l: sig["attn_recv"][l].unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)
        if name == "h2o_perhead":              # 대조군: 원본 H2O와 동일한 per-KV-head heavy-hitter (head 입도만 차이)
            ls = {l: sig["attn_recv_ph"][l] for l in range(NL)}          # (nkv, S)
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)
        if name.startswith("qattn_mmr"):       # MMR 한계효용: 중복 벌점으로 예산이 새 정보(사각지대 포함)로
            import torch.nn.functional as Fn
            _, lam, gt, *rest = name.split(":")
            E = sig["mmr_E"]["raw" if "raw" in rest else "psm"]
            s_att = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            if "pool" in rest:                 # gate16 이후 method = band+pooling → 그 위의 MMR 재검증
                s_att = Fn.avg_pool1d(s_att.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
            agg = mmr_scores(rank_norm(s_att), E, float(lam), int(gt), cr, recent_frac)
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name == "snapkv_q":                  # SnapKV+Q: 질문행 관측창 attention, per-layer 자기판단 + pooling(k=7)
            import torch.nn.functional as Fn
            ls = {l: Fn.avg_pool1d(sig["attn_obs"][l].view(1, 1, -1), kernel_size=7,
                                   stride=1, padding=3)[0] for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name.startswith("qattn_sentunit"):   # 의미 단위 선택: 경계=언어 구조 계산, attention=단위 내 증거
            _, agg_kind = name.split(":")
            s_att = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            out = torch.empty_like(s_att)
            for a, b in sig["sent_units"]:
                seg = s_att[a:b]
                out[a:b] = seg.max() if agg_kind == "max" else seg.mean()
            agg = rank_norm(out) + 0.001 * s_att        # 단위 점수 지배 + 단위 내 tiebreak(예산 경계용)
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name == "qattn_para_min":            # gate21: 질문 축 합의 — 표면형 불변 토큰만 (pool 후 min)
            import torch.nn.functional as Fn

            def _pooled(src):
                a = torch.stack([rank_norm(src[l]) for l in band]).mean(0)
                return Fn.avg_pool1d(a.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
            agg = torch.minimum(_pooled(sig["attn_last"]), _pooled(sig["attn_last_b"]))
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
        if name.startswith("qattn_adaptive"):   # gate22: 선택순서=bandmean_pool, cutoff=attention질량 커버리지 τ
            import torch.nn.functional as Fn
            tau = float(name.split(":")[1])
            agg = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            s = Fn.avg_pool1d(agg.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
            p = torch.stack([sig["attn_last"][l] for l in band]).mean(0).clamp_min(0)
            p[:4] = 0.0                         # sink 질량 제외(사전등록) 후 재정규화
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
                    "qattn_bandmean_pool_raw"):   # 분해/최종형(+pooling); _raw = rank-norm 없이 raw weight 평균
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
        elif name == "qattn_wl":               # 축1: query-민감도 가중 스펙트럼 (band 하이퍼파라미터 대체)
            agg = sum(WL[l] * rank_norm(sig["attn_last"][l]) for l in range(NL))
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
        elif name == "qattn_autoband":         # 축1 이산판: sens top-6 layer로 bandmean(위치가 데이터 유도)
            R = torch.stack([rank_norm(sig["attn_last"][l]) for l in AUTOBAND])
            ls = {l: R.mean(0).unsqueeze(0) for l in range(NL)}
        elif name == "qattn_comb":             # PSM: attention + 정화표현 내용(align_mass) 결합 (상보성 F1)
            s_att = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
            s_am = torch.stack([rank_norm(sig["align_mass"][l]) for l in band]).mean(0)
            agg = rank_norm(s_att) + rank_norm(s_am)
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
        elif name == "qattn_qirs":             # QIRS: attention + 질문유도 표현변화(비-attention 의미계산) 결합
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
    ap.add_argument("--doc_offset", type=int, default=0)   # gate13B: fresh docs 확증용 시작 인덱스
    ap.add_argument("--save_pred", action="store_true")    # gate20: faithfulness 평가용 생성문 저장
    ap.add_argument("--max_ctx", type=int, default=8000)
    ap.add_argument("--recent_frac", type=float, default=0.25)
    ap.add_argument("--n_sink", type=int, default=4)       # 20260710 keep-rule 실험: 0이면 sink 강제보존 해제(bandmean_pool 계열만)
    ap.add_argument("--pool_k", type=int, default=7)       # 20260711 Fig5c 스윕: bandmean_pool 계열 pooling 폭(홀수). 1=스무딩 없음
    ap.add_argument("--band_lo", type=int, default=23)
    ap.add_argument("--band_hi", type=int, default=28)
    ap.add_argument("--wl_json", default="results/axis1_sensitivity.json")
    ap.add_argument("--para_json", default="results/paraphrases.json")   # gate21
    ap.add_argument("--score_q", default="orig", choices=["orig", "para1"])  # gate21 Arm2: 스코어링 질문만 교체
    ap.add_argument("--stream_gen", action="store_true")   # 긴 ctx(31500): 생성도 스트리밍 eager로(메모리 안전). full/DSC 전용(attn weight 불요)
    ap.add_argument("--align_trunc", action="store_true")  # LongBench-표준 절단 정렬: total(ctx+question)==max_ctx가 되도록 ctx를 문서 진입 시 중간절단(snapkv_orig와 동일 bud) → 기존 베이스라인(their_full/h2o/chunkkv/d2o)과 직접비교 가능
    ap.add_argument("--q_first", action="store_true")      # Fig5 통제: 질문을 프리필 맨 앞에 배치(전 method 공통 프롬프트). 생성 질문 미첨부
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--device_map", default="", help="auto = 멀티GPU 샤딩(70B); CUDA_VISIBLE_DEVICES로 제한")
    ap.add_argument("--out", default="results/gate5_layerfocus.json")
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
    if args.stream_gen:                              # 생성 prefill/decode 전부 스트리밍 eager(31500 메모리 안전)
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
            if args.align_trunc:                     # LongBench-표준 정렬: ctx를 미리 중간절단해 total==max_ctx (snapkv_orig와 동일 bud). scoring/pipe 모두 이 ctx를 봄
                qn_a = len(tok.encode(ques, add_special_tokens=False))
                bud_a = args.max_ctx - qn_a - 64
                cid_a = tok.encode(ctx, add_special_tokens=False)
                if len(cid_a) > bud_a:
                    ctx = tok.decode(cid_a[:bud_a // 2] + cid_a[-(bud_a - bud_a // 2):])
            q_score, q_partner = ques, None          # gate21: 스코어링 질문(생성은 항상 ques)
            if args.q_first:                     # Fig5 통제: 질문을 프리필 '맨 앞'에 — obs-window 계열의 관측창엔 ctx 꼬리만 남음.
                qn_f = len(tok.encode(ques, add_special_tokens=False))   # q_score(DSC 스코어링)는 원질문 유지 = deferred 의미론
                cid_f = tok.encode(ctx, add_special_tokens=False)
                bud_f = args.max_ctx - qn_f - 64
                if len(cid_f) > bud_f:
                    cid_f = cid_f[:bud_f // 2] + cid_f[-(bud_f - bud_f // 2):]
                ctx = ques + "\n" + tok.decode(cid_f)
                ques = ""
            if args.score_q != "orig" or "qattn_para_min" in methods:
                pr = PARA.get(f"{task}:{si}")
                if pr is None:
                    print(f"  !! {task}#{si}: paraphrase 없음, skip", flush=True); continue
                if args.score_q == "para1":          # R1: q1으로 스코어링, para_min 파트너는 q2
                    q_score = Q_TEMPLATE[task].format(input=pr["q1"])
                    q_partner = Q_TEMPLATE[task].format(input=pr["q2"])
                else:                                # R0: 원질문 스코어링, para_min 파트너는 q1
                    q_partner = Q_TEMPLATE[task].format(input=pr["q1"])

            sig = None
            # DSC 계열은 attn_last만 사용 → hidden states 미저장(31500 메모리·속도). qattn_comb만 hidden 필요.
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
                    if args.stream_gen:              # per_layer_signals가 unpatch했을 수 있어 재패치(생성 메모리 안전)
                        patch_eager(capture_eager)
                    p_ctx, p_q = ctx, ques
                    if method in ORIG_PREFILL:     # 원논문대로: 질문이 프리필 끝(=관측창), ctx는 질문만큼 양보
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
