#!/usr/bin/env python
"""Aggregate LongBench/NIAH result JSONs: per-task x method mean (x100) + macro.

Usage: python analysis/aggregate_longbench.py 'results/*.json' [--ratio 0.9]
Records are deduped by (task, method, doc): the last occurrence wins, so shard
files and reruns can be globbed together safely.
"""
import argparse
import glob
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="+", help="result JSON files or globs")
    ap.add_argument("--ratio", type=float, default=None,
                    help="keep only records at this compression ratio")
    a = ap.parse_args()

    agg = defaultdict(dict)  # (task, method) -> {doc: score}
    for pat in a.globs:
        for f in sorted(glob.glob(pat)):
            d = json.load(open(f))
            for r in (d["recs"] if isinstance(d, dict) else d):
                if a.ratio is not None and abs(r.get("ratio", a.ratio) - a.ratio) > 1e-9:
                    continue
                agg[(r["task"], r["method"])][r.get("doc", r.get("idx"))] = r["score"]

    methods = sorted({m for _, m in agg})
    tasks = sorted({t for t, _ in agg})
    w = max(len(t) for t in tasks) + 1
    print(f"{'task':<{w}}" + "".join(f"{m[:20]:>22}" for m in methods))
    macro = defaultdict(list)
    for t in tasks:
        row = f"{t:<{w}}"
        for m in methods:
            s = agg.get((t, m))
            if s:
                v = 100 * sum(s.values()) / len(s)
                row += f"{v:>18.2f} n={len(s):<3}"
                macro[m].append(v)
            else:
                row += f"{'-':>22}"
        print(row)
    print(f"{'MACRO':<{w}}" + "".join(
        f"{sum(macro[m]) / len(macro[m]):>18.2f}     " if macro[m] else f"{'-':>22}"
        for m in methods))


if __name__ == "__main__":
    main()
