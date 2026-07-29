# DSC: Deferred Semantic Compression for KV Caches

Code for the paper *"Deferred Semantic Compression"* (under review). This repository
contains the method implementation, the LongBench / Needle-in-a-Haystack evaluation
harnesses, and scripts reproducing every table and figure in the paper.

## Method in one paragraph

DSC compresses the KV cache of a long context under a fixed retention budget in two
passes. **Pass 1 (scoring):** a single forward over `[context + question + chat
suffix + answer prefix]` (eager attention, no cache) captures the attention of the
final *readout* row onto every context token, at a small **band of semantic layers**
(e.g. layers 23–28 of Qwen3-8B). Per-layer scores are **rank-normalized**, averaged
over the band, and **span-smoothed** with a width-7 average pool. **Pass 2
(compressed prefill):** the context is prefilled alone with a **single shared
keep-mask** applied to every layer and head (top-k of the pooled score, with 4
attention-sink tokens and a recency floor of 25% of the keep budget force-kept), and
the question is appended only *after* compression (deferred prefill). The question
therefore never occupies cache budget, and all layers keep the same tokens.

## Repository layout

```
kvpress-main/       vendored NVIDIA kvpress 0.5.3 (Apache-2.0) — press base classes,
                    generation pipeline, official LongBench metrics
                    (one local edit: chunkkv_press.py eager-attention guard, baseline-only)
src/
  gate5_layerfocus.py   LongBench-21 harness (all methods, all ratios)  ← main entry point
  gate3_lwh2o.py        eager attention capture + per-layer scoring signals
  fisher_press.py       PrecomputedScorePress (injects DSC scores into kvpress)
  h2o_press.py          H2O baseline press
  run_longbench_full.py official LongBench prompts/metrics protocol constants
  niah_bench.py         Needle-in-a-Haystack sweep (lengths × depths × needles)
  qirs_gate.py, purified_mass.py   optional ablation-arm helpers
scripts/            reproduction runners (see REPRODUCE.md)
analysis/           result aggregation and table/figure builders
```

## Installation

Python ≥ 3.10 with a CUDA GPU (long-context runs at 31.5k tokens were executed on
96 GB cards; 8B models at shorter contexts fit smaller GPUs).

```bash
pip install -r requirements.txt
```

kvpress is vendored in-repo (`kvpress-main/`) and picked up automatically via
`sys.path` — no separate install needed.

## Quickstart

```bash
cd src
python gate5_layerfocus.py --model Qwen/Qwen3-8B \
  --tasks 2wikimqa,hotpotqa,multifieldqa_en \
  --methods full,qattn_bandmean_pool,snapkv_orig,h2o_stream \
  --ratios 0.9 --docs_per_task 20 --max_ctx 31500 --stream_gen \
  --band_lo 23 --band_hi 28 --pool_k 7 --n_sink 4 --recent_frac 0.25 \
  --device cuda:0 --out ../results/quickstart.json

python ../analysis/aggregate_longbench.py ../results/quickstart.json
```

`--ratios 0.9` = keep 10% of the context KV. Runs are resumable: rerunning with the
same `--out` skips completed `(task, doc, method, ratio)` records.

## Method names

| paper name | `--methods` name | prefill protocol |
|---|---|---|
| DSC (ours) | `qattn_bandmean_pool` | deferred (question appended after compression) |
| SnapKV | `snapkv_orig` | question inside compressed prefill (original setting) |
| PyramidKV | `pyramidkv` | question inside compressed prefill |
| ChunkKV | `chunkkv_orig` (`chunkkv` = question-free variant used at keep-1%) | question inside prefill / deferred |
| H2O | `h2o_stream` | deferred |
| Full cache | `full` | — |

The observation-window baselines (`snapkv_orig`, `pyramidkv`, `chunkkv_orig`)
*must* see the question inside the prefill (their original protocol); the harness
does this automatically. Do not compare them under the deferred protocol.

## Per-model semantic bands

| model | layers | band (`--band_lo --band_hi`) |
|---|---|---|
| Qwen3-4B | 36 | 23 28 |
| Qwen3-8B | 36 | 23 28 |
| Qwen3-14B | 40 | 30 35 |
| Llama-3-8B-Instruct | 32 | 22 27 |

Bands were selected once per model with a logit-lens KL divergence profile
(no downstream tuning); a ±2-layer shift or |B| ∈ {2,4,8} changes macro F1 by
≤1.1 points (n.s.), see the sensitivity sweep in the paper.

## Protocol notes (read before benchmarking)

- **Eager attention is required** (`attn_implementation="eager"`); the scoring
  forward recomputes attention in 1024-row chunks with fp32 softmax and stores only
  the readout row per layer — never enable `output_attentions` at long context.
- **Do not remove the sink guard** (`--n_sink 4`): span smoothing suppresses
  boundary tokens, and evicting the sinks collapses generation (−27.8 macro F1 at
  keep-10%).
- Qwen3 must generate with thinking disabled (the vendored pipeline default).
- LongBench loads with `trust_remote_code=True`; Llama-3 weights are gated (HF token).
- All reported scores are the official LongBench per-task metrics ×100; the macro is
  the equal-weight mean over 21 tasks.

## Reproduction

See [REPRODUCE.md](REPRODUCE.md) for the exact commands behind every table and
figure (main keep-10% table, retention sweep 30→1%, NIAH heatmaps and controls,
ablations, sensitivity sweeps).

## License

Apache-2.0 (see [LICENSE](LICENSE)). Vendored kvpress is Apache-2.0,
© 2024 NVIDIA Corporation.
