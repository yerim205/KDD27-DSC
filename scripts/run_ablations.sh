#!/usr/bin/env bash
# Component ablations + sensitivity sweeps on the 3-task QA subset at keep-10%.
# Usage:  bash scripts/run_ablations.sh <gpu>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-python}
G=${1:-0}
T="2wikimqa,hotpotqa,multifieldqa_en"
BASE=(--model Qwen/Qwen3-8B --ratios 0.9 --max_ctx 31500 --stream_gen
      --recent_frac 0.25 --n_sink 4 --device "cuda:$G")
mkdir -p "$ROOT/results"
cd "$ROOT/experiments"

# Table: full DSC vs rank-norm removed (_raw) vs per-layer self-selection (100 docs/task)
$PY gate5_layerfocus.py "${BASE[@]}" --tasks "$T" --docs_per_task 100 \
  --methods qattn_bandmean_pool,qattn_bandmean_pool_raw,qattn_perlayer \
  --band_lo 23 --band_hi 28 --pool_k 7 --out "$ROOT/results/ablation_arms.json"

# Band -> all layers
$PY gate5_layerfocus.py "${BASE[@]}" --tasks "$T" --docs_per_task 100 \
  --methods qattn_bandmean_pool --band_lo 0 --band_hi 35 --pool_k 7 \
  --out "$ROOT/results/ablation_alllayer.json"

# Smoothing-width sweep (50 docs/task)
for K in 1 3 5 9; do
  $PY gate5_layerfocus.py "${BASE[@]}" --tasks "$T" --docs_per_task 50 \
    --methods qattn_bandmean_pool --band_lo 23 --band_hi 28 --pool_k "$K" \
    --out "$ROOT/results/poolk_k$K.json"
done

# Band-size sweep |B| in {2,4,8} (default |B|=6 comes from ablation_arms.json)
for BB in "25 26 B2" "24 27 B4" "22 29 B8"; do
  set -- $BB
  $PY gate5_layerfocus.py "${BASE[@]}" --tasks "$T" --docs_per_task 50 \
    --methods qattn_bandmean_pool --band_lo "$1" --band_hi "$2" --pool_k 7 \
    --out "$ROOT/results/bandsize_$3.json"
done

# Recency-floor sweep
for RF in 0.10 0.15 0.20 0.35 0.50; do
  $PY gate5_layerfocus.py --model Qwen/Qwen3-8B --ratios 0.9 --max_ctx 31500 \
    --stream_gen --recent_frac "$RF" --n_sink 4 --device "cuda:$G" \
    --tasks "$T" --docs_per_task 50 --methods qattn_bandmean_pool \
    --band_lo 23 --band_hi 28 --pool_k 7 \
    --out "$ROOT/results/recfrac_${RF/0./0}.json"
done
