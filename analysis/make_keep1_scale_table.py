#!/usr/bin/env python
"""Qwen3-4B/14B keep-1% 21-task LaTeX table (same format as the paper's 8B table).

Values: results/qwen{4b,14b}_keep1_shard0-3.json (doc-dedupe aggregation), as written
by scripts/run_keep1.sh. Full column: the model's full-cache per-task values from the
keep-10% runs — the Full cache is independent of the compression ratio, so it is reused.
Incomplete tasks are listed with their n in a % comment at the top of the table
(auto-refreshed on rerun).
Usage: --model 4b|14b
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

B = Path(__file__).resolve().parents[1]
CATS = [
    ("Single-Doc QA", [("narrativeqa", "NarrativeQA"), ("qasper", "QASPER"),
                       ("multifieldqa_en", "MultiFieldQA-en"), ("multifieldqa_zh", "MultiFieldQA-zh")]),
    ("Multi-Doc QA", [("hotpotqa", "HotpotQA"), ("2wikimqa", "2WikiMQA"),
                      ("musique", "MuSiQue"), ("dureader", "DuReader")]),
    ("Few-Shot", [("trec", "TREC"), ("triviaqa", "TriviaQA"),
                  ("samsum", "SAMSum"), ("lsht", "LSHT")]),
    ("Summarization", [("gov_report", "GovReport"), ("qmsum", "QMSum"),
                       ("vcsum", "VCSum"), ("multi_news", "MultiNews")]),
    ("Synthetic", [("passage_count", "PassageCount"), ("passage_retrieval_en", "PassageRetrieval-en"),
                   ("passage_retrieval_zh", "PassageRetrieval-zh")]),
    ("Code", [("lcc", "LCC"), ("repobench-p", "RepoBench-P")]),
]
METHODS = ["snapkv_orig", "pyramidkv", "chunkkv", "h2o_stream", "qattn_bandmean_pool"]
N_EXPECT = {"lcc": 500, "repobench-p": 500, "multifieldqa_en": 150}  # all others: 200

# Full cache per-task (from the keep-10% full-cache runs; ratio-independent)
FULL = {
    "4b": {"narrativeqa": 24.77, "qasper": 40.43, "multifieldqa_en": 56.47, "multifieldqa_zh": 60.94,
           "hotpotqa": 60.82, "2wikimqa": 46.21, "musique": 34.93, "dureader": 32.06,
           "trec": 72.50, "triviaqa": 87.51, "samsum": 39.97, "lsht": 41.25,
           "gov_report": 31.54, "qmsum": 24.91, "vcsum": 14.40, "multi_news": 25.36,
           "passage_count": 6.00, "passage_retrieval_en": 99.00, "passage_retrieval_zh": 99.00,
           "lcc": 58.88, "repobench-p": 53.30},
    "14b": {"narrativeqa": 27.66, "qasper": 44.10, "multifieldqa_en": 52.71, "multifieldqa_zh": 65.19,
            "hotpotqa": 62.31, "2wikimqa": 55.17, "musique": 33.27, "dureader": 31.24,
            "trec": 70.00, "triviaqa": 90.93, "samsum": 41.95, "lsht": 50.75,
            "gov_report": 32.88, "qmsum": 24.38, "vcsum": 13.76, "multi_news": 24.95,
            "passage_count": 9.00, "passage_retrieval_en": 99.17, "passage_retrieval_zh": 99.50,
            "lcc": 67.22, "repobench-p": 65.34},
}
MODEL_TEX = {"4b": "Qwen3-4B", "14b": "Qwen3-14B"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["4b", "14b"], default="4b")
    args = ap.parse_args()
    tag = f"qwen{args.model}"

    agg = defaultdict(dict)  # (task, method) -> {doc: score}
    for i in range(4):
        f = B / "results" / f"{tag}_keep1_shard{i}.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        for r in (d["recs"] if isinstance(d, dict) else d):
            agg[(r["task"], r["method"])][r.get("doc", r.get("idx"))] = r["score"]
    if not agg:
        raise SystemExit(f"no results found (results/{tag}_keep1_shard0-3.json) — "
                         "run scripts/run_keep1.sh first")

    def val(t, m):
        s = agg.get((t, m), {})
        return round(100 * sum(s.values()) / len(s), 2) if s else None

    partial = []
    for _, rows in CATS:
        for t, _ in rows:
            n = len(agg.get((t, METHODS[0]), {}))
            if n != N_EXPECT.get(t, 200):
                partial.append(f"{t} {n}/{N_EXPECT.get(t, 200)}")

    def fmt_row(cells):
        vals = [v for v in cells if v is not None]
        if not vals:
            return ["--" for _ in cells]
        best = max(vals)
        below = [v for v in vals if v < best]
        second = max(below) if below else None
        out = []
        for v in cells:
            if v is None:
                out.append("--")
                continue
            s = f"{v:.2f}"
            if v == best:
                out.append(rf"\textbf{{{s}}}")
            elif v == second:
                out.append(rf"\underline{{{s}}}")
            else:
                out.append(s)
        return out

    L = [f"% {MODEL_TEX[args.model]} keep-1% (ratio 0.99) — full 21-task table",
         f"% source: results/{tag}_keep1_shard0-3.json (Full column from the"
         " keep-10% full-cache runs)"]
    if partial:
        L.append(f"% !! PARTIAL at build time: {', '.join(partial)} — auto-refreshed on rerun")
    L += [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
          rf"\caption{{Full LongBench results for {MODEL_TEX[args.model]} at keep-1\%"
          r" (99\% of the KV cache evicted; full test sets, protocol identical to the"
          r" keep-10\% runs). Bold and underline indicate the best and second-best"
          r" compressed methods in each row, respectively. Unlike the keep-10\%"
          r" tables, ChunkKV here is run under the question-free deferred prefill (same"
          r" protocol as \algname{} and H2O), not its original question-included prefill.}",
          rf"\label{{tab:longbench_{tag}_keep1}}",
          r"\begin{tabular}{llrrrrrr}", r"\toprule",
          r"Category & Dataset & Full & SnapKV & PyramidKV & ChunkKV & H2O & \textbf{DSC (ours)} \\",
          r"\midrule"]
    macro = defaultdict(list)
    for ci, (cat, rows) in enumerate(CATS):
        L += ["", rf"\multirow{{{len(rows)+1}}}{{*}}{{{cat}}}"]
        cvals = defaultdict(list)
        for t, name in rows:
            cells = [val(t, m) for m in METHODS]
            fv = FULL[args.model][t]
            L.append(rf"& {name:19s}& {fv:.2f} & " + " & ".join(fmt_row(cells)) + r" \\")
            for m, v in zip(METHODS, cells):
                if v is not None:
                    cvals[m].append(v); macro[m].append(v)
            cvals["full"].append(fv); macro["full"].append(fv)
        L += [r"\cmidrule(lr){2-8}", r"& \textit{Category avg.}"]
        cav = [round(sum(cvals[m]) / len(cvals[m]), 2) if cvals[m] else None for m in METHODS]
        fav = round(sum(cvals["full"]) / len(cvals["full"]), 2)
        L.append(rf"& {fav:.2f} & " + " & ".join(fmt_row(cav)) + r" \\")
        L.append(r"\midrule")
    mac = [round(sum(macro[m]) / len(macro[m]), 2) if macro[m] else None for m in METHODS]
    fmac = round(sum(macro["full"]) / len(macro["full"]), 2)
    L += ["", r"\multicolumn{2}{l}{\textbf{Macro (21 tasks)}}",
          rf"& {fmac:.2f} & " + " & ".join(fmt_row(mac)) + r" \\", "",
          r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out = B / "tables" / f"keep1_{tag}_table.tex"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"-> {out}")
    if partial:
        print(f"   PARTIAL: {', '.join(partial)}")
    print("   Macro:", f"Full {fmac:.2f} | " +
          " | ".join(f"{m} {v:.2f}" if v is not None else f"{m} --" for m, v in zip(METHODS, mac)))


if __name__ == "__main__":
    main()
