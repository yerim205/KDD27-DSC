# DSC: Decoupled Semantic Compression for KV Caches 🎯

<p align="center">
  <img src="assets/framework.png" alt="DSC framework" width="95%">
</p>

DSC decides *where to read importance from* before deciding *what to
keep*: it scores every context token with the readout-row attention of a small
**band of semantic layers** (rank-normalized mean + span smoothing), then applies
one **shared keep-mask across all layers and heads** in a **fused one-pass
prefill** over the context and query bundle. The query and generation-suffix
tokens are protected separately and do not consume the context retention
budget. At keep-10% on LongBench-21 (Qwen3-8B) DSC retains 96% of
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
from dsc import fused_generate

pipe = pipeline("kv-press-text-generation", model="Qwen/Qwen3-8B",
                device="cuda:0", torch_dtype=torch.bfloat16,
                model_kwargs={"attn_implementation": "eager"})   # eager is required

context = open("report.txt").read()
question = "What is the special magic number mentioned for Hanoi?"

# One prefill builds the KV cache and captures semantic-band readout attention.
# Context rows are then evicted while the complete query bundle stays protected.
answer = fused_generate(pipe.model, pipe.tokenizer, context, question,
                        compression_ratio=0.9,       # keep 10% of context KV
                        max_new_tokens=64)
```

**Stage 1 (semantic-band profiling).** The bands above were produced by the
query-free masked-reconstruction probe of the paper (Algorithm 1):
`experiments/stage1_profiling.py` reimplements it end-to-end, and
`experiments/profiles/` ships the reference sensitivity profiles for
Qwen3-4B/8B/14B. For a new model, run the probe and pass the
resulting band to `fused_generate(..., band=range(lo, hi + 1))`.

**One-pass vs two-pass.** The main experiment paths use the fused one-pass
implementation described in §3.3–3.4: standard fused attention computes the
prefill output, while only the final readout row is recomputed for semantic-band
layers. The resulting shared mask is applied to the cache built by that same
prefill. `make_dsc_press` and `capture_band_attention` remain available as the
more easily instrumented two-pass reference used for equivalence checks.

## Benchmarks

Everything in the paper is reproducible from `experiments/` + `scripts/` — the
LongBench-21 harness (all baselines under their original protocols), the
Needle-in-a-Haystack sweep with its controls, ablations, and sensitivity sweeps.
See **[REPRODUCE.md](REPRODUCE.md)** for per-table commands, and
`analysis/aggregate_longbench.py` for result aggregation.

| keep-10% | Full | SnapKV | PyramidKV | ChunkKV | H2O | **DSC** |
|---|---|---|---|---|---|---|
| macro F1 | 49.4 | 46.3 | 45.6 | 43.9 | 35.4 | **47.4** |

| keep-1% | Full | SnapKV | PyramidKV | ChunkKV | H2O | **DSC** |
|---|---|---|---|---|---|---|
| macro F1 | 49.4 | 20.3 | 20.5 | 14.7 | 25.8 | **32.1** |

Baseline protocol note: SnapKV / PyramidKV / ChunkKV run with the question inside
their compressed prefill (their original observation-window setting). DSC also
prefills the query bundle, but protects those tokens from context eviction and
scores context tokens only from the semantic-band readout rows. H2O uses its
separate streaming-signal path.

## Repository layout

```
dsc/                method package (fused one-pass + two-pass reference + profiling)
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
