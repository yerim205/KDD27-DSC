#!/usr/bin/env bash
# Main LongBench-21 run (default keep-10% = --ratios 0.9).
# Usage:  bash scripts/run_longbench_keep10.sh <shard 0-3>
# Env:    MODEL (default Qwen/Qwen3-8B), BLO/BHI (band, default 23/28),
#         RATIOS (default 0.9), MAXCTX (default 31500), PY (default python)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-python}
MODEL=${MODEL:-Qwen/Qwen3-8B}
BLO=${BLO:-23}; BHI=${BHI:-28}
RATIOS=${RATIOS:-0.9}
MAXCTX=${MAXCTX:-31500}
i=$1
SHARDS=(
  "trec,triviaqa,samsum,lsht,gov_report,qmsum"
  "narrativeqa,qasper,multifieldqa_en,multifieldqa_zh,lcc,repobench-p"
  "hotpotqa,2wikimqa,musique,dureader"
  "passage_count,passage_retrieval_en,passage_retrieval_zh,vcsum,multi_news"
)
TAG=$(basename "$MODEL" | tr 'A-Z/' 'a-z_')
mkdir -p "$ROOT/results" "$ROOT/logs"
cd "$ROOT/experiments"
$PY gate5_layerfocus.py --model "$MODEL" --tasks "${SHARDS[$i]}" \
  --methods full,qattn_bandmean_pool,snapkv_orig,pyramidkv,chunkkv_orig,h2o_stream \
  --ratios "$RATIOS" --docs_per_task 500 --max_ctx "$MAXCTX" --stream_gen \
  --band_lo "$BLO" --band_hi "$BHI" --pool_k 7 --n_sink 4 --recent_frac 0.25 \
  --device "cuda:$i" --out "$ROOT/results/${TAG}_r${RATIOS}_shard$i.json" \
  2>&1 | tee -a "$ROOT/logs/${TAG}_r${RATIOS}_shard$i.log"
