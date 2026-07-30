# DSC: Decoupled Semantic Compression for KV Caches 🎯

Official implementation of *"Decoupled Semantic Compression"* (under double-blind review).

<p align="center">
  <img src="assets/framework.png" alt="DSC framework" width="95%">
</p>

**TL;DR** — DSC decides *where to read importance from* before deciding *what to
keep*: it scores every context token with the readout-row attention of a small
**band of semantic layers** (rank-normalized mean + span smoothing), then applies
one **shared keep-mask across all layers and heads** in a **deferred prefill** —
the question is attached only *after* the cache is compressed, so it never
consumes cache budget. At keep-10% on LongBench-21 (Qwen3-8B) DSC retains 96% of
the full-cache macro score; at keep-1% it degrades gently (32.1 macro) while
observation-window baselines collapse (SnapKV 20.3).

## Requirements

- Python ≥ 3.10, CUDA GPU (31.5k-token runs used 96 GB cards; smaller contexts fit smaller GPUs)
- `torch >= 2.3.1`, `transformers >= 4.56, < 5.3` (paper: torch 2.9.0, transformers 5.2.0)
- [kvpress](https://github.com/NVIDIA/kvpress) ≥ 0.5.3 (PyPI) — DSC plugs into its press/pipeline API

```bash
pip install -r requirements.txt   # full experiment environment
pip install -e .                  # just the dsc package (torch/transformers/kvpress deps)
```

## Quick Start

```python
import torch
from transformers import pipeline
from dsc import make_dsc_press          # registers the kvpress generation pipeline

pipe = pipeline("kv-press-text-generation", model="Qwen/Qwen3-8B",
                device="cuda:0", torch_dtype=torch.bfloat16,
                model_kwargs={"attn_implementation": "eager"})   # eager is required

context = open("report.txt").read()
question = "What is the special magic number mentioned for Hanoi?"

# Pass 1 — scoring forward (question-conditioned band attention):
press = make_dsc_press(pipe.model, pipe.tokenizer, context, question,
                       compression_ratio=0.9)      # keep 10% of the context KV

# Pass 2 — compressed context-only prefill; the question is appended AFTER compression:
answer = pipe(context, question=question, press=press)["answer"]
```

`make_dsc_press` resolves the semantic band from the loaded model's frozen
Stage-1 profile (`dsc.BANDS`: Qwen3-4B/8B → layers 23–28, Qwen3-14B → 30–35,
Llama-3-8B → 22–27; unprofiled models raise with instructions to run Stage 1)
and exposes every knob (`band`, `pool_k=7`, `n_sink=4`, `recent_frac=0.25`).
⚠️ Keep the sink guard: removing it costs −27.8 macro F1 at keep-10%.

**Stage 1 (semantic-band profiling).** The bands above were produced by the
query-free masked-reconstruction probe of the paper (Algorithm 1):
`experiments/stage1_profiling.py` reimplements it end-to-end, and
`experiments/profiles/` ships the reference sensitivity profiles for
Qwen3-4B/8B/14B and Llama-3-8B. For a new model, run the probe and pass the
resulting band to `make_dsc_press(..., band=(lo, hi))`.

**One-pass vs two-pass.** This repository implements the two-pass reference of
Appendix D.1 (a separate scoring forward, then the compressed context-only
prefill). The fused one-pass implementation described in §3.3–3.4 produces
bit-identical keep masks; the reference form is released because it is simpler
to read and to instrument.

## Benchmarks

Everything in the paper is reproducible from `experiments/` + `scripts/` — the
LongBench-21 harness (all baselines under their original protocols), the
Needle-in-a-Haystack sweep with its controls, ablations, and sensitivity sweeps.
See **[REPRODUCE.md](REPRODUCE.md)** for per-table commands, and
`analysis/aggregate_longbench.py` for result aggregation.

| keep-10% (Qwen3-8B, LongBench-21 macro) | Full | SnapKV | PyramidKV | ChunkKV | H2O | **DSC** |
|---|---|---|---|---|---|---|
| macro F1 | 49.4 | 46.3 | 45.6 | 43.9 | 35.4 | **47.4** |

| keep-1% | Full | SnapKV | PyramidKV | ChunkKV | H2O | **DSC** |
|---|---|---|---|---|---|---|
| macro F1 | 49.4 | 20.3 | 20.5 | 14.7 | 25.8 | **32.1** |

Baseline protocol note: SnapKV / PyramidKV / ChunkKV run with the question inside
their compressed prefill (their original observation-window setting); DSC and H2O
never see the question in the prefill.

## Repository layout

```
dsc/                clean method package (press + band-attention scoring, ~250 LOC)
experiments/        LongBench-21 harness, NIAH sweep, Stage-1 profiling, protocol constants
experiments/profiles/  reference Stage-1 sensitivity profiles per model
scripts/            one-command reproduction runners
analysis/           aggregation and table/figure builders
```

## Citation

The paper is under double-blind review; citation information will be added upon
publication.

## License

Apache-2.0 (see [LICENSE](LICENSE)). Depends on NVIDIA kvpress (Apache-2.0);
`experiments/calculate_metrics.py` is the official LongBench scorer from the
kvpress evaluation suite and retains its NVIDIA copyright header.
