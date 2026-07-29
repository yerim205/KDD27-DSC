#!/usr/bin/env bash
# keep-1% (ratio 0.99) full-test-set runs, 21 tasks in 4 shards.
# Usage:  bash scripts/run_keep1.sh <qwen8b|qwen4b|qwen14b> <shard 0-3>
# Note: ChunkKV runs as `chunkkv` (question-free deferred prefill) at keep-1%,
#       matching the paper's keep-1% protocol (stated in the table captions).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-python}
case "$1" in
  qwen8b)  MODEL=Qwen/Qwen3-8B;  BLO=23; BHI=28 ;;
  qwen4b)  MODEL=Qwen/Qwen3-4B;  BLO=23; BHI=28 ;;
  qwen14b) MODEL=Qwen/Qwen3-14B; BLO=30; BHI=35 ;;
  *) echo "unknown model tag $1"; exit 1 ;;
esac
i=$2
SHARDS=(
  "trec,triviaqa,samsum,lsht,gov_report,qmsum"
  "narrativeqa,qasper,multifieldqa_en,multifieldqa_zh,lcc,repobench-p"
  "hotpotqa,2wikimqa,musique,dureader"
  "passage_count,passage_retrieval_en,passage_retrieval_zh,vcsum,multi_news"
)
mkdir -p "$ROOT/results" "$ROOT/logs"
cd "$ROOT/experiments"
$PY gate5_layerfocus.py --model "$MODEL" --tasks "${SHARDS[$i]}" \
  --methods qattn_bandmean_pool,snapkv_orig,pyramidkv,chunkkv,h2o_stream \
  --ratios 0.99 --docs_per_task 500 --max_ctx 31500 --stream_gen \
  --band_lo "$BLO" --band_hi "$BHI" --pool_k 7 --n_sink 4 --recent_frac 0.25 \
  --device "cuda:$i" --out "$ROOT/results/$1_keep1_shard$i.json" \
  2>&1 | tee -a "$ROOT/logs/$1_keep1_shard$i.log"
