"""DSC: Decoupled Semantic Compression for KV caches."""
try:
    import kvpress  # noqa: F401  (registers the 'kv-press-text-generation' pipeline)
except ImportError as e:
    raise ImportError(
        "DSC builds on NVIDIA kvpress — install it first: pip install kvpress"
    ) from e

from .press import DSCPress                             # noqa: E402
from .scoring import (capture_band_attention, context_ids,  # noqa: E402
                      dsc_scores, rank_norm)

__all__ = ["DSCPress", "make_dsc_press", "capture_band_attention", "dsc_scores",
           "rank_norm", "context_ids", "BANDS"]

# Frozen Stage-1 outputs (Algorithm 1: masked-reconstruction profiling, run once
# per model and fixed for all downstream use). The reference sensitivity profiles
# behind these bands are in experiments/profiles/; regenerate with
# experiments/stage1_profiling.py.
BANDS = {
    "qwen3-4b": (23, 28),
    "qwen3-8b": (23, 28),
    "qwen3-14b": (30, 35),
    "meta-llama-3-8b": (22, 27),
}


def _profiled_band(model):
    name = (getattr(model.config, "name_or_path", "") or "").lower()
    for key, band in BANDS.items():
        if key in name.replace("_", "-"):
            return band
    return None


def make_dsc_press(model, tokenizer, context, question="", answer_prefix="",
                   compression_ratio=0.9, band=None, pool_k=7, n_sink=4,
                   recent_frac=0.25, max_ctx=None):
    """Build a DSCPress for `context` (pass 1 of the two-pass protocol).

    Runs the scoring forward over [context + question + chat suffix +
    answer_prefix] (eager attention required), aggregates the readout-row
    attention over the semantic `band` (rank-normalized mean + width-`pool_k`
    average pooling), and returns a press whose single shared score is applied
    to every layer and head.

    Pass 2 is the compressed, context-only prefill — run generation with the
    kvpress pipeline so the question is appended only AFTER compression::

        answer = pipe(context, question=question, press=press)["answer"]

    `band` defaults to the frozen Stage-1 band of the loaded model
    (`dsc.BANDS`). The band is model-specific by design — for a model that has
    not been profiled, run Stage 1 once and pass the resulting `(lo, hi)`.
    """
    if band is None:
        band = _profiled_band(model)
        if band is None:
            raise ValueError(
                f"No profiled semantic band for {model.config.name_or_path!r}. "
                "The band is a per-model Stage-1 output, not a depth heuristic: "
                "run `python experiments/stage1_profiling.py --model <name>` once "
                "and pass band=(lo, hi)."
            )
    NL = model.config.num_hidden_layers
    attn, _ = capture_band_attention(model, tokenizer, context, question,
                                     answer_prefix, max_ctx)
    agg = dsc_scores(attn, range(band[0], band[1] + 1), pool_k)
    layer_scores = {l: agg.unsqueeze(0) for l in range(NL)}
    return DSCPress(compression_ratio=compression_ratio, n_sink=n_sink,
                    recent_frac=recent_frac, layer_scores=layer_scores)
