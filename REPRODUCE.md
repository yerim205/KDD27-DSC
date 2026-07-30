# Reproducing the paper

All commands run from the repo root unless noted. `$PY` = your python. Results are
JSON files of records `{task, idx, method, ratio, score}`; aggregate any set of them
with `analysis/aggregate_longbench.py '<glob>'`. Every runner is resumable via its
`--out` file.

Rough cost at 31.5k-token context on one 96 GB GPU: ~40–60 s per document per
method for 8B models. The full keep-10% table (21 tasks × ~4,750 docs × 6 methods)
is a multi-GPU, multi-day run; the ablation/sweep runs are hours each.

## 0. Stage 1: semantic-band profiling (Algorithm 1)

```bash
cd experiments
python stage1_profiling.py --model Qwen/Qwen3-8B --device cuda:0 \
  --out profiles/recon_divergence_new.json
```

Query-free masked-reconstruction probe on 8 QASPER validation papers (~5 min on
one GPU). Reference profiles from the paper are in `experiments/profiles/`
(`sens.Ein_kl` per layer). On Qwen3-8B this script reproduces the reference
profile exactly (Spearman 1.000, max per-layer |Δ| = 1e-4, peak layer 28) and
recovers the paper's raw E_KL band [25–30]; `profiles/recon_divergence_repro8b.json`
is one such rerun for comparison.

## 1. Main LongBench-21 table (keep-10%)

Four task shards, one GPU each:

```bash
for i in 0 1 2 3; do bash scripts/run_longbench_keep10.sh $i & done
python analysis/aggregate_longbench.py 'results/qwen3-8b_r0.9_shard*.json'
```

Other models: `MODEL=Qwen/Qwen3-4B bash scripts/run_longbench_keep10.sh 0` (band
23–28), `MODEL=Qwen/Qwen3-14B BLO=30 BHI=35 ...`, `MODEL=meta-llama/Meta-Llama-3-8B-Instruct
BLO=22 BHI=27 MAXCTX=8000 ...` (Llama used max_ctx 8000; not comparable to Qwen rows).

## 2. Retention sweep (keep-30/20/10/5%)

Same script with `RATIOS=0.7`, `0.8`, `0.9`, `0.95` (`RATIOS` env). The
budget-sweep figure is then `python analysis/make_fig_keep1.py` (the audited macro
values are recorded in-script).

## 3. keep-1% tables (99% evicted)

```bash
# args: model tag (qwen8b|qwen4b|qwen14b) and GPU/shard index 0-3
for i in 0 1 2 3; do bash scripts/run_keep1.sh qwen8b $i & done
python analysis/make_keep1_scale_table.py --model 4b   # after the 4B run
```

Note: at keep-1% ChunkKV runs as `chunkkv` (question-free deferred prefill), unlike
the keep-10% tables — stated in the table captions.

## 4. Needle-in-a-Haystack

```bash
bash scripts/run_niah.sh 0        # keep-10% and keep-5% sweeps, 550 cases each
                                  # (5 lengths x 11 depths x 10 needles)
```

No manual data step: the haystacks download automatically from the Hugging Face
hub (`THUDM/LongBench` gov_report; `alessiodevoto/paul_graham_essays` for
`--haystack pg`), and the needles (city, magic number, insertion position) are
generated in-code from fixed seeds.

Controls from the paper (uncomment in the script): PyramidKV arm, shuffled-haystack
composition control (`--shuffle_docs`), 50-city needle pool (`--city_pool ext`),
Paul-Graham haystack (`--haystack pg`), leakage controls (`dsc_qend`, `dsc_noq`),
and the artifact controls (`random_guard` = random scores under the DSC guards,
`dsc_noguard` = band score with the guards removed).

## 5. Ablations (component table)

```bash
bash scripts/run_ablations.sh 0
```

Runs, on the 3-task QA subset (2WikiMQA/HotpotQA/MFQA-en, keep-10%):
- `ablation_arms.json` — full DSC + rank-norm removed (`_raw`) + per-layer
  self-selection (`qattn_perlayer`), 100 docs/task
- `ablation_alllayer.json` — band widened to all layers (`--band_lo 0 --band_hi 35`)
- `poolk_k{1,3,5,9}.json` — smoothing-width sweep, 50 docs/task
- `bandsize_B{2,4,8}.json` — band-size sweep (25–26 / 24–27 / 22–29)
- `recfrac_*.json` — recency-floor sweep (0.10–0.50)

Paired deltas vs the default arm use a per-document paired bootstrap (5,000
resamples, seed 0) on the doc intersection.

## 6. Case studies

The generated-context visualizations and keep-set case studies join compressed-run
keep-sets and regenerated answers against specific LongBench documents
(e.g. Qasper #73, 2WikiMQA #6) and the NIAH instance L8000/depth50/seed0. The
pipeline scripts are intentionally omitted from this release for size; the recorded
predictions they render are reproduced by the runs above with `--save_pred`.

## Environment

Experiments in the paper: Python 3.10.20, torch 2.9.0+cu128, transformers 5.2.0,
datasets 2.21.0, accelerate 1.13.0, kvpress 0.5.3 (PyPI), 4× 96 GB GPUs
(driver-level details in the paper appendix). Greedy decoding everywhere;
`max_new_tokens` = official LongBench per-task value + 20.
