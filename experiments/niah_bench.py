#!/usr/bin/env python
"""NIAH (Needle-in-a-Haystack) sweep — DSC vs SnapKV(orig) vs full vs h2o @ keep10.

Counterpart of the SnapKV paper's pressure test (§5.1.1): length 4k→31.5k × depth 0→100% ×
10 needles per cell (--needles; 5 lengths × 11 depths × 10 = 550 cases per budget).
- haystack: concatenated LongBench gov_report documents (formal English reports — the needle
            stands out superficially). --haystack pg swaps in the original NIAH standard
            (Paul Graham essays, kvpress source) — needle/question/scoring/seeds are identical,
            only the haystack domain changes (single-variable control).
- needle:   "The special magic number mentioned in this report for {city} is {number}."
- question: "What is the special magic number mentioned for {city}?"
- scoring:  whether the gold-answer number string appears in the output (0/1)
- DSC: band[23-28] rank-mean + pool k7 + sink4/recent25% (same settings as the 31.5k benchmark)
Output: results_niah/niah.json (resume supported)
"""
import argparse, json, random, sys, time
from pathlib import Path

import torch

import os
# kvpress is a pip dependency (pip install kvpress); local modules resolve from this dir.
ANISO = Path(__file__).resolve().parent
sys.path.insert(0, str(ANISO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import pipeline as hf_pipeline                       # noqa: E402
from kvpress import SnapKVPress, PyramidKVPress                        # noqa: E402
from precomputed_press import PrecomputedScorePress                         # noqa: E402
from attention_signals import (per_layer_signals, rank_norm, patch_eager,  # noqa: E402
                               capture_eager)
from dsc.profiling import resolve_profiled_band                           # noqa: E402
from dsc.fused import fused_generate                                      # noqa: E402
from resume import validate_resume_config                                 # noqa: E402

CITIES = ["Chicago", "Amsterdam", "Nairobi", "Lisbon", "Osaka", "Bogota", "Helsinki",
          "Marrakesh", "Auckland", "Reykjavik", "Valparaiso", "Tbilisi", "Hanoi", "Quebec", "Porto"]
# Needle-diversity control: extended 50-city pool. Used only with --city_pool ext
# (the default path keeps CITIES, fully preserving the 165-case seeds).
# 15 original + 35 added = 50 cities.
CITIES_EXT = CITIES + [
    "Montreal", "Seville", "Bergen", "Dakar", "Kyoto", "Tallinn", "Cusco", "Antwerp",
    "Ljubljana", "Kigali", "Bordeaux", "Wellington", "Salzburg", "Muscat", "Turin",
    "Gothenburg", "Cebu", "Almaty", "Rotterdam", "Nagoya", "Bruges", "Cardiff", "Zagreb",
    "Medellin", "Fukuoka", "Vilnius", "Ghent", "Palermo", "Recife", "Naha", "Bilbao",
    "Adelaide", "Odense", "Chennai", "Toulouse"]
LENGTHS = [4000, 8000, 16000, 24000, 31500]
DEPTHS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
NEEDLES_PER = 10
CTX_PREFIX = ("Below is a collection of excerpts from government reports. "
              "Read them carefully and answer the question.\n\n{context}")
CTX_PREFIX_PG = ("Below is a collection of essays. "
                 "Read them carefully and answer the question.\n\n{context}")
Q_TMPL = "\n\nQuestion: What is the special magic number mentioned for {city}?"
ANS_PREFIX = "\nAnswer: The special magic number is"


def build_doc_ids(tok, need_tokens, source="gov"):
    """Per-document token lists from gov_report (for shuffled composition). Collects up to
    20x need_tokens so that shuffling varies not only the document 'order' but also the
    'subset' per case. source='pg': original NIAH standard haystack
    (alessiodevoto/paul_graham_essays, ~700k tok), split by paragraph, same structure."""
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
    """shuffle=False: fixed document order (reproduces earlier runs). True: unique
    composition per case (SnapKV §5.4.1 counterpart — controls the 'specific context'
    confound, seed-deterministic). cities: city pool (default CITIES, 15 cities —
    preserves existing seeds); CITIES_EXT (50) for the diversity control."""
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
    body = length - len(nid) - 120                       # headroom for prefix/question
    pos = int(body * depth_pct / 100)
    ctx_ids = filler_ids[:pos] + nid + filler_ids[pos:body]
    ctx = prefix.format(context=tok.decode(ctx_ids))
    ques = Q_TMPL.format(city=city)
    return ctx, ques, number, city


def dsc_press(sig, cr, band, recent_frac=0.25, n_sink=4):
    import torch.nn.functional as Fn
    agg = torch.stack([rank_norm(sig["attn_last"][l]) for l in band]).mean(0)
    agg = Fn.avg_pool1d(agg.view(1, 1, -1), kernel_size=7, stride=1, padding=3)[0, 0]
    ls = {l: agg.unsqueeze(0) for l in range(sig["NL"])}
    return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac,
                                 n_sink=n_sink, layer_scores=ls)


def h2o_press_from(sig, cr):
    ls = {l: sig["attn_recv"][l].unsqueeze(0) for l in range(sig["NL"])}
    return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)


def h2o_perhead_press_from(sig, cr):
    """H2O per-head: keeps heavy-hitters per KV head as in the original (differs from h2o_stream only in head granularity)."""
    ls = {l: sig["attn_recv_ph"][l] for l in range(sig["NL"])}          # (nkv, Sctx)
    return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--methods", default="full,snapkv_orig,dsc,h2o_stream")
    ap.add_argument("--ratio", type=float, default=0.9)
    ap.add_argument("--profile", default="",
                    help="Stage-1 profile JSON; defaults to the bundled model profile")
    ap.add_argument("--band_size", type=int, default=6)
    ap.add_argument("--band_lo", type=int, default=None,
                    help="explicit paper/control override; requires --band_hi")
    ap.add_argument("--band_hi", type=int, default=None,
                    help="explicit paper/control override; requires --band_lo")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results_niah/niah.json")
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    ap.add_argument("--needles", type=int, default=NEEDLES_PER)
    ap.add_argument("--shuffle_docs", action="store_true",
                    help="unique haystack composition per case (SnapKV §5.4.1 control)")
    ap.add_argument("--haystack", default="gov", choices=["gov", "pg"],
                    help="filler source: gov_report (default) / pg (original NIAH Paul Graham essays)")
    ap.add_argument("--city_pool", default="default", choices=["default", "ext"],
                    help="needle city pool: default (15 cities, preserves existing seeds) / ext (50, diversity control)")
    args = ap.parse_args()
    cities = CITIES_EXT if args.city_pool == "ext" else CITIES
    if (args.band_lo is None) != (args.band_hi is None):
        ap.error("--band_lo and --band_hi must be provided together")
    if args.band_lo is not None:
        band = list(range(args.band_lo, args.band_hi + 1))
        band_source = "explicit"
    else:
        resolved, source = resolve_profiled_band(
            args.model, args.profile or None, args.band_size
        )
        band = list(range(resolved[0], resolved[1] + 1))
        band_source = str(source)
    args.resolved_band = band
    args.band_source = band_source
    methods = args.methods.split(",")
    lengths = [int(x) for x in args.lengths.split(",")]
    depths = [int(x) for x in args.depths.split(",")]

    out = Path(__file__).resolve().parent / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    if out.exists():
        try:
            previous = json.load(open(out))
            validate_resume_config(previous.get("config"), vars(args))
            recs = previous.get("recs", [])
            print(f"[resume] {len(recs)} recs", flush=True)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot resume from malformed result file {out}: {exc}") from exc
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
                sigs = {}                               # (saw_q, saw_ap, recv, recv_ph) → sig, one forward per case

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
                    elif m == "pyramidkv":              # SnapKV family: question-in-prefill (ORIG_PREFILL convention)
                        press = PyramidKVPress(compression_ratio=args.ratio)
                    elif m == "dsc":                    # paper method: fused one-pass prefill
                        press = None
                    elif m == "dsc_qend":               # Arm A: readout = end of question (⊆ SnapKV observation window)
                        sig = get_sig(True, False); press = dsc_press(sig, args.ratio, band)
                    elif m == "dsc_noq":                # Arm B: query-free compression (excludes question and prefix)
                        sig = get_sig(False, False); press = dsc_press(sig, args.ratio, band)
                    elif m == "dsc_noguard":            # artifact control 2: band score alone, sink/recency guards removed
                        sig = get_sig(True, True)
                        press = dsc_press(sig, args.ratio, band, recent_frac=0.0, n_sink=0)
                    elif m == "random_guard":           # artifact control 1: uniform random scores under the same guards
                        sig = get_sig(True, True)
                        g = torch.Generator().manual_seed(1000 * length + 10 * depth + seed)
                        r = torch.rand(sig["Sctx"], generator=g).unsqueeze(0)
                        press = PrecomputedScorePress(compression_ratio=args.ratio, recent_frac=0.25,
                                                      n_sink=4, layer_scores={l: r for l in range(sig["NL"])})
                    elif m == "h2o_stream":             # default variant: query-aware, head-mean
                        sig = get_sig(True, True, recv=True); press = h2o_press_from(sig, args.ratio)
                    elif m == "h2o_perhead":            # control differing only in head granularity (per-KV-head, as in original H2O)
                        sig = get_sig(True, True, recv_ph=True)
                        press = h2o_perhead_press_from(sig, args.ratio)
                    else:
                        raise ValueError(m)
                    patch_eager(capture_eager)          # streaming eager for generation (memory-safe at 31.5k)
                    p_ctx, p_q = ctx, ques
                    if m in ("snapkv_orig", "pyramidkv"):   # per original paper: question at prefill end (observation window)
                        p_ctx, p_q = ctx + ques, ""
                    try:
                        if m == "dsc":
                            pred = fused_generate(
                                model, tok, p_ctx, p_q, ANS_PREFIX,
                                max_new_tokens=24, compression_ratio=args.ratio,
                                band=band, pool_k=7, n_sink=4,
                                recent_frac=0.25, max_ctx=31500,
                            )
                        else:
                            pred = pipe(p_ctx, question=p_q, answer_prefix=ANS_PREFIX, press=press,
                                        max_new_tokens=24, max_context_length=31500)["answer"]
                    except Exception as e:
                        print(f"  !! L{length} d{depth} s{seed} {m}: {type(e).__name__}: {e}", flush=True)
                        torch.cuda.empty_cache(); continue
                    sc = 1.0 if number in pred else 0.0
                    recs.append(dict(length=length, depth=depth, seed=seed, method=m,
                                     score=sc, city=city, pred=pred[:120],
                                     readout=(sig or {}).get("readout")))   # record observation scope used for scoring
                json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
            print(f"[L{length} d{depth}] t={time.time()-t0:.0f}s recs={len(recs)}", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
