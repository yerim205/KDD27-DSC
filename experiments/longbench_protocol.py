#!/usr/bin/env python
"""Full LongBench (21 tasks) x keep30% (cr=0.7) benchmark — Influence-KV (fisher_self_gv) vs baselines.

Official LongBench prompts/maxlen (kvpress create_huggingface_dataset.py = THUDM/LongBench pred.py).
- sdpa methods: full, fisher_self_gv (our final method), kvzip, kvzip_plus, snapkv, keydiff, random
- eager method : h2o (faithful H2OPress, needs attention weights) — run as a separate job
fisher-family scores are injected via PrecomputedScorePress (per layer/head rank-norm top-(1-cr)).
Per-task official metric (dataset2metric); classification tasks pass all_classes. Results saved incrementally.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import pipeline as hf_pipeline  # noqa: E402
from kvpress import KeyDiffPress, RandomPress, KVzipPress, SnapKVPress  # noqa: E402
from calculate_metrics import dataset2metric  # noqa: E402
from h2o_press import H2OPress  # noqa: E402
from precomputed_press import PrecomputedScorePress  # noqa: E402


def context_ids(tokenizer, ctx, max_ctx):
    """Match the pipeline preprocessing used for context-only tokenization."""
    if tokenizer.chat_template is None:
        text = (getattr(tokenizer, "bos_token", "") or "") + ctx
    else:
        separator = "#" * (len(ctx) + 10)
        templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": ctx + separator}],
            add_generation_prompt=True,
            tokenize=False,
        )
        text = templated.split(separator)[0]
    ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)[0]
    return ids[:max_ctx]

# ---- Official LongBench config (THUDM/LongBench pred.py) ----
CTX_PREFIX = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\n",
    "qasper": 'You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\n',
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\n",
    "multifieldqa_zh": "阅读以下文字并用中文简短回答：\n\n{context}\n\n现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\n",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\n",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\n",
    "dureader": "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\n",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\n",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\n",
    "vcsum": "下面有一段会议记录，请你阅读后，写一段总结，总结会议的内容。\n会议记录：\n{context}\n\n",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n",
    "lsht": "请判断给定新闻的类别，下面是一些例子。\n\n{context}\n",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\n",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n",
    "passage_retrieval_zh": "以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n",
    "lcc": "Please complete the code given below. \n{context}",
    "repobench-p": "Please complete the code given below. \n{context}",
}
Q_TEMPLATE = {
    "narrativeqa": "Question: {input}\n\n", "qasper": "Question: {input}\n\n",
    "multifieldqa_en": "Question: {input}\n", "multifieldqa_zh": "问题：{input}\n",
    "hotpotqa": "Question: {input}\n", "2wikimqa": "Question: {input}\n",
    "musique": "Question: {input}\n", "dureader": "问题：{input}\n",
    "gov_report": "Now, write a one-page summary of the report.\n\n", "qmsum": "Query: {input}\n",
    "multi_news": "Now, write a one-page summary of all the news.\n\n", "vcsum": "",
    "trec": "{input}", "triviaqa": "{input}", "samsum": "{input}", "lsht": "{input}",
    "passage_count": "Please enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\n",
    "passage_retrieval_en": '{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like "Paragraph 1", "Paragraph 2", etc.\n\n',
    "passage_retrieval_zh": '{input}\n\n请输入摘要所属段落的编号。答案格式必须是"段落1"，"段落2"等格式\n\n',
    "lcc": "{input}", "repobench-p": "{input}",
}
ANS_PREFIX = {
    "narrativeqa": "Answer:", "qasper": "Answer:", "multifieldqa_en": "Answer:",
    "multifieldqa_zh": "回答：", "hotpotqa": "Answer:", "2wikimqa": "Answer:",
    "musique": "Answer:", "dureader": "回答：", "gov_report": "Summary:", "qmsum": "Answer:",
    "trec": "Type:", "multi_news": "Summary:", "samsum": "Summary:", "triviaqa": "Answer:",
    "vcsum": "会议总结：", "lsht": "类别：", "passage_count": "The final answer is: ",
    "passage_retrieval_en": "The answer is: ", "passage_retrieval_zh": "答案是：",
    "lcc": "Next line of code:\n", "repobench-p": "Next line of code:\n",
}
MAXNEW = {
    "narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "multifieldqa_zh": 64,
    "hotpotqa": 32, "2wikimqa": 32, "musique": 32, "dureader": 128, "gov_report": 512,
    "qmsum": 512, "multi_news": 512, "vcsum": 512, "trec": 64, "triviaqa": 32,
    "samsum": 128, "lsht": 64, "passage_count": 32, "passage_retrieval_en": 32,
    "passage_retrieval_zh": 32, "lcc": 64, "repobench-p": 64,
}
ALL_TASKS = list(MAXNEW.keys())   # 21
PRECOMP_KEYS = ("fisher_self_gv", "fisher_self_v", "fisher_self_taylor")
BASELINES = ("full", "random", "keydiff", "kvzip", "kvzip_plus", "snapkv", "h2o")


def make_baseline(name, cr):
    if name == "full":
        return None
    if name == "random":
        return RandomPress(compression_ratio=cr)
    if name == "keydiff":
        return KeyDiffPress(compression_ratio=cr)
    if name == "snapkv":
        return SnapKVPress(compression_ratio=cr)
    if name == "kvzip":
        return KVzipPress(compression_ratio=cr)
    if name == "kvzip_plus":
        return KVzipPress(compression_ratio=cr, kvzip_plus_normalization=True)
    if name == "h2o":
        return H2OPress(compression_ratio=cr)
    raise ValueError(name)


def to_layer_dict(layer_list):
    return {li: t for li, t in enumerate(layer_list)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tasks", default=",".join(ALL_TASKS))
    ap.add_argument("--docs_per_task", type=int, default=200)
    ap.add_argument("--cr", type=float, default=0.7)
    ap.add_argument("--ratios", default=None, help="Comma-separated list of cr values (e.g. 0.7,0.9); gv scoring is shared across them. Defaults to --cr if unset")
    ap.add_argument("--budgets", default=None, help="Comma-separated absolute token budgets (e.g. 9450,3150). Same semantics as baselines: keep min(seq,budget); no compression if seq<=budget. Overrides --ratios")
    ap.add_argument("--methods", default="fisher_self_gv")
    ap.add_argument("--max_ctx", type=int, default=31500)   # matches baseline protocol (31500); gv uses the lowmem path
    ap.add_argument("--recent_frac", type=float, default=0.25)   # H2O-style recency protection (fair vs baselines); 0.25 robust
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results/longbench_full.json")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    out = here / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    methods = args.methods.split(",")
    tasks = [t for t in args.tasks.split(",") if t]
    want_self = any(m in methods for m in PRECOMP_KEYS)
    attn_impl = "eager" if "h2o" in methods else "sdpa"

    from datasets import load_dataset
    print(f"[load] {args.model} attn={attn_impl} cr={args.cr} tasks={tasks}", flush=True)
    pipe = hf_pipeline("kv-press-text-generation", model=args.model, device=args.device,
                       torch_dtype=torch.bfloat16, model_kwargs={"attn_implementation": attn_impl})
    model, tokenizer = pipe.model, pipe.tokenizer
    model.eval()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    recs = []
    if out.exists():            # resume: skip already-finished (task,idx,method) entries
        try:
            recs = json.load(open(out)).get("recs", [])
            print(f"[resume] {len(recs)} existing recs", flush=True)
        except Exception:
            recs = []
    budgets = [int(x) for x in args.budgets.split(",")] if args.budgets else None
    ratios = [float(x) for x in args.ratios.split(",")] if args.ratios else [args.cr]
    # In absolute-budget mode, key done-checks/saves by budget label; otherwise by ratio label
    keylist = budgets if budgets else ratios
    done = {(r["task"], r["idx"], r["method"], r.get("budget", r.get("ratio"))) for r in recs}
    t0 = time.time()

    for task in tasks:
        try:
            data = load_dataset("THUDM/LongBench", task, split="test", trust_remote_code=True)
        except Exception as e:
            print(f"  !! load {task}: {type(e).__name__}: {e}", flush=True); continue
        metric = dataset2metric[task]; mnew = MAXNEW[task] + 20
        for si in range(min(args.docs_per_task, len(data))):
            s = data[si]
            ans = [g for g in (s.get("answers") or [""]) if str(g).strip()]
            if not ans:
                continue
            allc = s.get("all_classes")
            inp = s.get("input", "")
            if task == "trec": inp = inp.removesuffix("Type:")
            elif task == "triviaqa": inp = inp.removesuffix("Answer:")
            elif task == "samsum": inp = inp.removesuffix("Summary:")
            ctx = CTX_PREFIX[task].format(context=s["context"])
            if len(ctx) > args.max_ctx * 4:
                ctx = ctx[: args.max_ctx * 2] + ctx[-args.max_ctx * 2:]
            ques = Q_TEMPLATE[task].format(input=inp)

            fres = {}
            if want_self:
                import fisher_kv as fk
                if all((task, si, m, k) in done for m in methods for k in keylist):
                    continue
                cids = context_ids(tokenizer, ctx, args.max_ctx)
                tf = time.time()
                try:
                    gv = fk.compute_gv_lowmem(model, cids)     # lowmem: ckpt + chunked CE + v_proj hook (31500 OK)
                    fres["fisher_self_gv"] = gv
                except Exception as e:
                    print(f"  !! gv {task}#{si} (n={len(cids)}): {type(e).__name__}: {e}", flush=True)
                    model.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
                torch.cuda.empty_cache()

            n_ctx = len(cids) if want_self else None
            for method in methods:
                for k in keylist:
                    if (task, si, method, k) in done:
                        continue
                    # budget mode: k = absolute tokens. cr_eff = max(0, 1-budget/seq) -> no compression if seq<=budget (same as baselines)
                    if budgets:
                        seq = n_ctx if n_ctx is not None else len(context_ids(tokenizer, ctx, args.max_ctx))
                        cr = max(0.0, 1.0 - k / max(seq, 1))
                        rec_extra = dict(budget=k, ratio=round(cr, 4))
                    else:
                        cr = k; rec_extra = dict(ratio=k)
                    if method in PRECOMP_KEYS:
                        if method not in fres:
                            continue
                        press = PrecomputedScorePress(compression_ratio=cr, recent_frac=args.recent_frac,
                                                      layer_scores=to_layer_dict(fres[method]))
                    else:
                        press = make_baseline(method, cr)
                    try:
                        pred = pipe(ctx, question=ques, answer_prefix=ANS_PREFIX[task], press=press,
                                    max_new_tokens=mnew, max_context_length=args.max_ctx)["answer"]
                    except Exception as e:
                        print(f"  !! {task}#{si} {method} k={k}: {type(e).__name__}: {e}", flush=True)
                        torch.cuda.empty_cache(); continue
                    sc = max(metric(pred.lstrip(), g, all_classes=allc) for g in ans)
                    recs.append(dict(task=task, idx=si, method=method, score=sc, **rec_extra))
            if si % 10 == 0:
                json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
                print(f"  [{task}#{si}] tot={time.time()-t0:.0f}s recs={len(recs)}", flush=True)
        json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
        print(f"[task done] {task}  recs={len(recs)}  tot={time.time()-t0:.0f}s", flush=True)

    json.dump({"config": vars(args), "recs": recs}, open(out, "w"))
    # summary: per-task mean ×100
    agg = defaultdict(list)
    for r in recs:
        agg[(r["task"], r["method"])].append(r["score"])
    print(f"\n[done] {time.time()-t0:.0f}s -> {out} ({len(recs)} recs)")
    print("%-22s" % "task" + "".join("%-12s" % m for m in methods))
    for task in tasks:
        row = "%-22s" % task
        for m in methods:
            v = agg.get((task, m))
            row += "%-12s" % ("%.2f" % (100 * np.mean(v)) if v else "-")
        print(row)


if __name__ == "__main__":
    main()
