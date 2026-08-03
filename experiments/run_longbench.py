#!/usr/bin/env python
"""LongBench-21 harness: DSC vs KV-eviction baselines under their original protocols.

Methods (--methods):
  full                        no compression
  qattn_bandmean_pool         DSC (band rank-norm mean + span smoothing, shared mask)
  qattn_bandmean_pool_raw     ablation: rank normalization removed
  qattn_perlayer              ablation: each layer keeps its own tokens
  snapkv / snapkv_orig        SnapKV (deferred / original question-in-prefill protocol)
  pyramidkv                   PyramidKV (question-in-prefill)
  chunkkv / chunkkv_orig      ChunkKV (deferred / question-in-prefill)
  h2o_stream / h2o_perhead    H2O analogs on this pipeline (head-mean / per-KV-head)

Observation-window methods (ORIG_PREFILL) get the question inside the compressed
prefill per their papers; DSC and the H2O variants never see the question in the
prefill. Resumable via --out. Output: {"config", "recs": [{task, idx, method,
ratio, score}]}.
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

# kvpress is a pip dependency (pip install kvpress); local modules resolve from this dir.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import pipeline as hf_pipeline                            # noqa: E402
from kvpress import SnapKVPress                                             # noqa: E402
from calculate_metrics import dataset2metric                              # noqa: E402
from precomputed_press import PrecomputedScorePress                            # noqa: E402
from longbench_protocol import CTX_PREFIX, Q_TEMPLATE, ANS_PREFIX, MAXNEW  # noqa: E402
from attention_signals import per_layer_signals, rank_norm, patch_eager, capture_eager  # noqa: E402
from dsc.profiling import resolve_profiled_band                                  # noqa: E402
from dsc.fused import fused_generate                                             # noqa: E402
from resume import validate_resume_config                                        # noqa: E402

TASKS = ["qasper", "2wikimqa", "hotpotqa", "musique", "multifieldqa_en"]
OURS = ["qattn_perlayer", "qattn_bandmean_pool", "qattn_bandmean_pool_raw"]
N_SINK = 4                                           # sink tokens force-kept in the keep-set (bandmean_pool family, --n_sink)
POOL_K = 7                                           # span-smoothing width for the bandmean_pool family (odd, --pool_k); 7 = validated default
# obs-window methods that need the original-paper setting (question at end of prefill = inside the observation window) — same ctx transform as snapkv_orig
ORIG_PREFILL = {"snapkv_orig", "pyramidkv", "chunkkv_orig"}


def is_ours(name):
    """Methods scored via the precomputed-signal path (per_layer_signals + PrecomputedScorePress)."""
    return name in OURS or name in ("h2o_stream", "h2o_perhead")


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
    if name == "pyramidkv":
        from kvpress import PyramidKVPress
        return PyramidKVPress(compression_ratio=cr)
    if is_ours(name):
        NL = sig["NL"]
        if name == "h2o_stream":               # H2O (our pipeline): per-layer cumulative attention (recv) heavy-hitter + recent 50%
            ls = {l: sig["attn_recv"][l].unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)
        if name == "h2o_perhead":              # control: same per-KV-head heavy-hitter as original H2O (differs only in head granularity)
            ls = {l: sig["attn_recv_ph"][l] for l in range(NL)}          # (nkv, S)
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=0.5, n_sink=0, layer_scores=ls)
        if name in ("qattn_bandmean_pool", "qattn_bandmean_pool_raw"):   # DSC (+ rank-norm ablation)
            import torch.nn.functional as Fn
            src = sig["attn_last"]
            if name == "qattn_bandmean_pool_raw":
                agg = torch.stack([src[l].float() for l in band]).mean(0)
            else:
                agg = torch.stack([rank_norm(src[l]) for l in band]).mean(0)
            agg = Fn.avg_pool1d(agg.view(1, 1, -1), kernel_size=POOL_K, stride=1, padding=POOL_K // 2)[0, 0]
            ls = {l: agg.unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=N_SINK, layer_scores=ls)
        if name == "qattn_perlayer":            # ablation: each layer keeps its own tokens
            ls = {l: sig["attn_last"][l].unsqueeze(0) for l in range(NL)}
            return PrecomputedScorePress(compression_ratio=cr, recent_frac=recent_frac, n_sink=4, layer_scores=ls)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--methods", default="full,qattn_bandmean_pool,snapkv_orig,pyramidkv,chunkkv_orig,h2o_stream")
    ap.add_argument("--ratios", default="0.5,0.7,0.9")
    ap.add_argument("--docs_per_task", type=int, default=20)
    ap.add_argument("--doc_offset", type=int, default=0)   # start index into each task's doc list (disjoint confirmation runs)
    ap.add_argument("--save_pred", action="store_true")    # save generations alongside scores
    ap.add_argument("--max_ctx", type=int, default=8000)
    ap.add_argument("--recent_frac", type=float, default=0.25)
    ap.add_argument("--n_sink", type=int, default=4)       # 0 disables forced sink retention (bandmean_pool family only)
    ap.add_argument("--pool_k", type=int, default=7)       # span-smoothing width for the bandmean_pool family (odd); 1 = no smoothing
    ap.add_argument("--profile", default="",
                    help="Stage-1 profile JSON; defaults to the bundled model profile")
    ap.add_argument("--band_size", type=int, default=6)
    ap.add_argument("--band_lo", type=int, default=None,
                    help="explicit paper/ablation override; requires --band_hi")
    ap.add_argument("--band_hi", type=int, default=None,
                    help="explicit paper/ablation override; requires --band_lo")
    ap.add_argument("--stream_gen", action="store_true")   # long ctx (31500): generation also via streaming eager (memory-safe). full/DSC only (no attn weights needed)
    ap.add_argument("--align_trunc", action="store_true")  # LongBench-standard truncation alignment: middle-truncate ctx at document entry so total(ctx+question)==max_ctx (same budget as snapkv_orig) → directly comparable with baselines' reported settings
    ap.add_argument("--q_first", action="store_true")      # control: put the question at the very start of prefill (same prompt for all methods). No question appended at generation
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--device_map", default="", help="auto = multi-GPU sharding (70B); restrict via CUDA_VISIBLE_DEVICES")
    ap.add_argument("--out", default="results/run_longbench.json")
    args = ap.parse_args()
    global N_SINK, POOL_K
    N_SINK = args.n_sink
    POOL_K = args.pool_k
    assert POOL_K >= 1 and POOL_K % 2 == 1, "--pool_k must be odd"

    HERE = Path(__file__).resolve().parent
    out = HERE / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in args.tasks.split(",") if t]
    methods = args.methods.split(",")
    ratios = [float(x) for x in args.ratios.split(",")]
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
    # The paper method uses the fused one-pass path. Ablations/H2O still need
    # precomputed signals and the kvpress pipeline.
    need_sig = any(is_ours(m) and m != "qattn_bandmean_pool" for m in methods)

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

    from datasets import load_dataset
    recs = []
    if out.exists():
        try:
            previous = json.load(open(out))
            validate_resume_config(previous.get("config"), vars(args))
            recs = previous.get("recs", [])
            print(f"[resume] {len(recs)} recs", flush=True)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot resume from malformed result file {out}: {exc}") from exc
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
            q_score = ques                       # scoring question (generation always uses ques)
            if args.q_first:                     # control: question at the very start of prefill — obs-window methods see only the ctx tail in their observation window.
                qn_f = len(tok.encode(ques, add_special_tokens=False))   # q_score (DSC scoring) keeps the original question = deferred semantics
                cid_f = tok.encode(ctx, add_special_tokens=False)
                bud_f = args.max_ctx - qn_f - 64
                if len(cid_f) > bud_f:
                    cid_f = cid_f[:bud_f // 2] + cid_f[-(bud_f - bud_f // 2):]
                ctx = ques + "\n" + tok.decode(cid_f)
                ques = ""

            sig = None
            if need_sig and any((task, si, m, r) not in done for m in methods
                                if is_ours(m) and m != "qattn_bandmean_pool" for r in ratios):
                # DSC family uses only attn_last → skip storing hidden states (memory/speed at 31500)
                sig = per_layer_signals(model, tok, ctx, q_score, ANS_PREFIX[task], args.max_ctx,
                                        attn_only=True,
                                        recv=("h2o_stream" in methods),
                                        recv_ph=("h2o_perhead" in methods))

            for method in methods:
                for cr in ratios:
                    if (task, si, method, cr) in done:
                        continue
                    p_ctx, p_q = ctx, ques
                    if method in ORIG_PREFILL:     # per the original papers: question at end of prefill (= observation window); ctx cedes room for the question
                        qn = len(tok.encode(ques, add_special_tokens=False))
                        cid = tok.encode(ctx, add_special_tokens=False)
                        bud = args.max_ctx - qn - 64
                        if len(cid) > bud:
                            cid = cid[:bud // 2] + cid[-(bud - bud // 2):]
                        p_ctx, p_q = tok.decode(cid) + "\n" + ques, ""
                    try:
                        if method == "qattn_bandmean_pool":
                            pred = fused_generate(
                                model, tok, p_ctx, p_q, ANS_PREFIX[task],
                                max_new_tokens=mnew, compression_ratio=cr, band=band,
                                pool_k=args.pool_k, n_sink=args.n_sink,
                                recent_frac=args.recent_frac, max_ctx=args.max_ctx,
                            )
                        else:
                            press = make_press(method, cr, args.recent_frac, sig, band)
                            if args.stream_gen:
                                patch_eager(capture_eager)
                            pred = pipe(p_ctx, question=p_q, answer_prefix=ANS_PREFIX[task], press=press,
                                        max_new_tokens=mnew, max_context_length=args.max_ctx)["answer"]
                    except Exception as e:
                        print(f"  !! {task}#{si} {method} cr={cr}: {type(e).__name__}: {e}", flush=True)
                        torch.cuda.empty_cache(); continue
                    sc = max(metric(pred.lstrip(), g, all_classes=allc) for g in ans)
                    rec = dict(task=task, idx=si, method=method, ratio=cr, score=sc)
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
