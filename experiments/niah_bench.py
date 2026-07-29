#!/usr/bin/env python
"""NIAH (Needle-in-a-Haystack) 스윕 — DSC vs SnapKV(orig) vs full vs h2o @ keep10.

SnapKV 원논문(§5.1.1)의 pressure test 대응: 길이 4k→31.5k × depth 0→100% × 3 needle.
- haystack: LongBench gov_report 문서 연결(영문 공식 보고서 — needle이 표층적으로 튐)
            --haystack pg 시 원조 NIAH 표준(Paul Graham essays, kvpress 소스)으로 교체
            — needle/질문/채점/시드 동일, haystack 도메인만 단일변수 통제
- needle:   "The special magic number mentioned in this report for {city} is {number}."
- question: "What is the special magic number mentioned for {city}?"
- 채점:     정답 숫자 문자열 포함 여부 (0/1)
- DSC: band[23-28] rank-mean + pool k7 + sink4/recent25% (31.5k 벤치와 동일 설정)
출력: results_niah/niah.json (resume 지원)
"""
import argparse, json, random, sys, time
from pathlib import Path

import torch

import os
# Repo root = parent of src/; override with BASELINE_EXP_ROOT if needed.
BASELINE_EXP = Path(os.environ.get("BASELINE_EXP_ROOT", "")) if os.environ.get("BASELINE_EXP_ROOT") \
    else Path(__file__).resolve().parents[1]
KVPRESS = BASELINE_EXP / "kvpress-main"
ANISO = Path(__file__).resolve().parent
sys.path.insert(0, str(KVPRESS))
sys.path.insert(0, str(KVPRESS / "evaluation" / "benchmarks" / "longbench"))
sys.path.insert(0, str(ANISO.parent)); sys.path.insert(0, str(ANISO))

from transformers import pipeline as hf_pipeline                       # noqa: E402
from kvpress import SnapKVPress, PyramidKVPress                        # noqa: E402
from fisher_press import PrecomputedScorePress                         # noqa: E402
from gate3_lwh2o import (per_layer_signals, rank_norm, patch_eager, capture_eager,  # noqa: E402
                         unpatch_eager)

CITIES = ["Chicago", "Amsterdam", "Nairobi", "Lisbon", "Osaka", "Bogota", "Helsinki",
          "Marrakesh", "Auckland", "Reykjavik", "Valparaiso", "Tbilisi", "Hanoi", "Quebec", "Porto"]
# 다양성 통제(2026-07-22): "15개 도시 고정" 반론 차단용 확장 풀. --city_pool ext 시에만 사용
# (기본 경로는 CITIES 그대로라 기존 165케이스 시드 완전 보존). 15개 원본 + 35개 추가 = 50개.
CITIES_EXT = CITIES + [
    "Montreal", "Seville", "Bergen", "Dakar", "Kyoto", "Tallinn", "Cusco", "Antwerp",
    "Ljubljana", "Kigali", "Bordeaux", "Wellington", "Salzburg", "Muscat", "Turin",
    "Gothenburg", "Cebu", "Almaty", "Rotterdam", "Nagoya", "Bruges", "Cardiff", "Zagreb",
    "Medellin", "Fukuoka", "Vilnius", "Ghent", "Palermo", "Recife", "Naha", "Bilbao",
    "Adelaide", "Odense", "Chennai", "Toulouse"]
LENGTHS = [4000, 8000, 16000, 24000, 31500]
DEPTHS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
NEEDLES_PER = 3
CTX_PREFIX = ("Below is a collection of excerpts from government reports. "
              "Read them carefully and answer the question.\n\n{context}")
CTX_PREFIX_PG = ("Below is a collection of essays. "
                 "Read them carefully and answer the question.\n\n{context}")
Q_TMPL = "\n\nQuestion: What is the special magic number mentioned for {city}?"
ANS_PREFIX = "\nAnswer: The special magic number is"


def build_doc_ids(tok, need_tokens, source="gov"):
    """gov_report 문서별 토큰 리스트 (셔플 조성용). need_tokens의 20배까지 수집 —
    셔플 시 케이스마다 문서 '순서'뿐 아니라 '부분집합'도 달라지도록 풀을 크게.
    source='pg': 원조 NIAH 표준 haystack(alessiodevoto/paul_graham_essays, ~700k tok)을
    문단 단위로 분할해 같은 구조로 반환."""
    from datasets import load_dataset
    docs, tot = [], 0
    if source == "pg":
        data = load_dataset("alessiodevoto/paul_graham_essays", split="test")
        chunks = [c for c in data[0]["context"].split("\n\n") if c.strip()]
        for c in chunks:
            d = tok.encode(c + "\n\n", add_special_tokens=False)
            docs.append(d); tot += len(d)
            if tot >= 20 * need_tokens:
                break
        assert tot >= need_tokens, f"PG haystack {tot} < need {need_tokens} tokens"
        return docs
    data = load_dataset("THUDM/LongBench", "gov_report", split="test", trust_remote_code=True)
    for s in data:
        d = tok.encode(s["context"] + "\n\n", add_special_tokens=False)
        docs.append(d); tot += len(d)
        if tot >= 20 * need_tokens:
            break
    return docs


def make_case(tok, docs, length, depth_pct, seed, shuffle=False, prefix=CTX_PREFIX, cities=CITIES):
    """shuffle=False: 문서 고정 순서(기존 재현). True: 케이스별 고유 조성
    (SnapKV §5.4.1 대응 — 'specific context' 교란 통제, 시드 결정적).
    cities: 도시 풀(기본 CITIES 15개 → 기존 시드 보존). CITIES_EXT(50개)로 다양성 통제."""
    rng = random.Random(1000 * length + 10 * depth_pct + seed)
    city = cities[rng.randrange(len(cities))]
    number = str(rng.randrange(1_000_000, 9_999_999))
    if shuffle:
        order = list(range(len(docs)))
        rng.shuffle(order)
    else:
        order = list(range(len(docs)))
    filler_ids = []
    for di in order:
        filler_ids.extend(docs[di])
        if len(filler_ids) >= length:
            break
    needle = (f"\nThe special magic number mentioned in this report for {city} "
              f"is {number}.\n")
    nid = tok.encode(needle, add_special_tokens=False)
    body = length - len(nid) - 120                       # 프리픽스/질문 여유
    pos = int(body * depth_pct / 100)
    ctx_ids = filler_ids[:pos] + nid + filler_ids[pos:body]
    ctx = prefix.format(context=tok.decode(ctx_ids))
    ques = Q_TMPL.format(city=city)
    return ctx, ques, number, city


def dsc_press(sig, cr, band):
    import torch.nn.functional as Fn
    agg = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
    agg = Fn.avg_pool1d(agg.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
    ls = {l: agg.unsqueeze(0) for l in range(sig["NL"])}
    return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.25, n_sink=4, layer_scores=ls)


def h2o_press_from(sig, cr):
    ls = {l: sig["attn_recv"][l].unsqueeze(0) for l in range(sig["NL"])}
    return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)


def h2o_perhead_press_from(sig, cr):
    """H2O per-head: 원본과 동일하게 KV-head별 heavy-hitter를 유지 (h2o_stream과 head 입도만 다름)."""
    ls = {l: sig["attn_recv_ph"][l] for l in range(sig["NL"])}          # (nkv, Sctx)
    return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--methods", default="full,snapkv_orig,dsc,h2o_stream")
    ap.add_argument("--ratio", type=float, default=0.9)
    ap.add_argument("--band_lo", type=int, default=23)
    ap.add_argument("--band_hi", type=int, default=28)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results_niah/niah.json")
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    ap.add_argument("--needles", type=int, default=NEEDLES_PER)
    ap.add_argument("--shuffle_docs", action="store_true",
                    help="케이스별 고유 haystack 조성 (SnapKV §5.4.1 통제)")
    ap.add_argument("--haystack", default="gov", choices=["gov", "pg"],
                    help="필러 소스: gov_report(기존) / pg(원조 NIAH Paul Graham essays)")
    ap.add_argument("--city_pool", default="default", choices=["default", "ext"],
                    help="needle 도시 풀: default(15개, 기존 시드 보존) / ext(50개, 다양성 통제)")
    args = ap.parse_args()
    cities = CITIES_EXT if args.city_pool == "ext" else CITIES
    band = list(range(args.band_lo, args.band_hi + 1))
    methods = args.methods.split(",")
    lengths = [int(x) for x in args.lengths.split(",")]
    depths = [int(x) for x in args.depths.split(",")]

    out = Path(__file__).resolve().parent / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    if out.exists():
        try:
            recs = json.load(open(out)).get("recs", [])
            print(f"[resume] {len(recs)} recs", flush=True)
        except Exception:
            recs = []
    done = {(r["length"], r["depth"], r["seed"], r["method"]) for r in recs}

    pipe = hf_pipeline("kv-press-text-generation", model=args.model, device=args.device,
                       torch_dtype=torch.bfloat16, model_kwargs={"attn_implementation": "eager"})
    model, tok = pipe.model, pipe.tokenizer; model.eval()
    docs = build_doc_ids(tok, max(lengths) + 2000, source=args.haystack)
    prefix = CTX_PREFIX_PG if args.haystack == "pg" else CTX_PREFIX
    t0 = time.time()

    for length in lengths:
        for depth in depths:
            for seed in range(args.needles):
                ctx, ques, number, city = make_case(tok, docs, length, depth, seed,
                                                    shuffle=args.shuffle_docs, prefix=prefix,
                                                    cities=cities)
                todo = [m for m in methods if (length, depth, seed, m) not in done]
                if not todo:
                    continue
                sigs = {}                               # (saw_q, saw_ap, recv, recv_ph) → sig, 케이스당 1 forward

                def get_sig(saw_q, saw_ap, recv=False, recv_ph=False):
                    key = (saw_q, saw_ap, recv, recv_ph)
                    if key not in sigs:
                        sigs[key] = per_layer_signals(
                            model, tok, ctx, ques if saw_q else "", ANS_PREFIX if saw_ap else "",
                            31500, attn_only=True, recv=recv, recv_ph=recv_ph)
                    return sigs[key]

                for m in todo:
                    sig = None
                    if m == "full":
                        press = None
                    elif m == "snapkv_orig":
                        press = SnapKVPress(compression_ratio=args.ratio)
                    elif m == "pyramidkv":              # SnapKV-계열: 질문-포함 prefill (ORIG_PREFILL 규약)
                        press = PyramidKVPress(compression_ratio=args.ratio)
                    elif m == "dsc":                    # 원구현: readout = answer prefix 끝
                        sig = get_sig(True, True); press = dsc_press(sig, args.ratio, band)
                    elif m == "dsc_qend":               # Arm A: readout = 질문 끝 (⊆ SnapKV 관측창)
                        sig = get_sig(True, False); press = dsc_press(sig, args.ratio, band)
                    elif m == "dsc_noq":                # Arm B: query-free 압축 (질문·프리픽스 모두 배제)
                        sig = get_sig(False, False); press = dsc_press(sig, args.ratio, band)
                    elif m == "h2o_stream":             # 기존: query-aware, head-mean
                        sig = get_sig(True, True, recv=True); press = h2o_press_from(sig, args.ratio)
                    elif m == "h2o_perhead":            # head 입도만 다른 대조군 (원본 H2O와 동일 per-KV-head)
                        sig = get_sig(True, True, recv_ph=True)
                        press = h2o_perhead_press_from(sig, args.ratio)
                    elif m == "h2o":                    # 원본 충실 참조 — 전체 attention 필요, 짧은 컨텍스트 전용
                        from h2o_press import H2OPress
                        press = H2OPress(compression_ratio=args.ratio)
                    else:
                        raise ValueError(m)
                    if m == "h2o":
                        unpatch_eager()                 # H2OPress는 output[1] 실제 attention 필요 (≤8k만 가능)
                    else:
                        patch_eager(capture_eager)      # 생성 스트리밍 eager (31.5k 메모리 안전)
                    p_ctx, p_q = ctx, ques
                    if m in ("snapkv_orig", "pyramidkv"):   # 원논문대로 질문이 프리필 끝(관측창)
                        p_ctx, p_q = ctx + ques, ""
                    try:
                        pred = pipe(p_ctx, question=p_q, answer_prefix=ANS_PREFIX, press=press,
                                    max_new_tokens=24, max_context_length=31500)["answer"]
                    except Exception as e:
                        print(f"  !! L{length} d{depth} s{seed} {m}: {type(e).__name__}: {e}", flush=True)
                        torch.cuda.empty_cache(); continue
                    sc = 1.0 if number in pred else 0.0
                    recs.append(dict(length=length, depth=depth, seed=seed, method=m,
                                     score=sc, city=city, pred=pred[:120],
                                     readout=(sig or {}).get("readout")))   # 스코어링 시점 관측 범위 기록
                json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
            print(f"[L{length} d{depth}] t={time.time()-t0:.0f}s recs={len(recs)}", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
