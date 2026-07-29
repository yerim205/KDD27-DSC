#!/usr/bin/env bash
# Needle-in-a-Haystack sweep: lengths {4k..31.5k} x depths {0..100%} x 10 needles
# (550 cases per budget).
# Usage:  bash scripts/run_niah.sh <gpu>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-python}
G=${1:-0}
cd "$ROOT/experiments"

# keep-10% and keep-5% main arms (results land in experiments/results_niah/)
$PY niah_bench.py --model Qwen/Qwen3-8B --methods full,snapkv_orig,dsc,h2o_stream \
  --ratio 0.9  --band_lo 23 --band_hi 28 --device "cuda:$G" --out results_niah/niah_keep10.json
$PY niah_bench.py --model Qwen/Qwen3-8B --methods full,snapkv_orig,dsc,h2o_stream \
  --ratio 0.95 --band_lo 23 --band_hi 28 --device "cuda:$G" --out results_niah/niah_keep5.json

# PyramidKV arms
$PY niah_bench.py --model Qwen/Qwen3-8B --methods pyramidkv --ratio 0.9  \
  --band_lo 23 --band_hi 28 --device "cuda:$G" --out results_niah/niah_pyr_k10.json
$PY niah_bench.py --model Qwen/Qwen3-8B --methods pyramidkv --ratio 0.95 \
  --band_lo 23 --band_hi 28 --device "cuda:$G" --out results_niah/niah_pyr_k5.json

# Controls (uncomment as needed):
# --shuffle_docs                    haystack-composition control
# --city_pool ext                   50-city needle pool
# --haystack pg                     Paul Graham essays haystack (original NIAH filler)
# --methods dsc_qend,dsc_noq        leakage controls (question-end / query-free readout)
# --methods random_guard,dsc_noguard  artifact controls: random scores under the DSC guards /
#   band score with the guards removed; the paper's 18-case subset is
#   --lengths 8000,31500 --depths 25,50,75 --needles 3 --ratio 0.95
