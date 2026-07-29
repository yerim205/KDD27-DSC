"""DSC: Decoupled Semantic Compression for KV caches."""
import sys
from pathlib import Path

try:
    import kvpress  # noqa: F401  (registers the 'kv-press-text-generation' pipeline)
except ImportError:                                    # fall back to the vendored copy
    _VENDORED = Path(__file__).resolve().parents[1] / "kvpress-main"
    if not _VENDORED.exists():
        raise
    sys.path.insert(0, str(_VENDORED))
    import kvpress  # noqa: F401

from .press import DSCPress                             # noqa: E402
from .scoring import (capture_band_attention, context_ids,  # noqa: E402
                      dsc_scores, rank_norm)

__all__ = ["DSCPress", "make_dsc_press", "capture_band_attention", "dsc_scores",
           "rank_norm", "context_ids", "BANDS"]

# Semantic bands profiled per model family (logit-lens KL divergence; see paper).
# Keyed by num_hidden_layers: Qwen3-4B/8B (36), Qwen3-14B (40), Llama-3-8B (32).
BANDS = {36: (23, 28), 40: (30, 35), 32: (22, 27)}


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

    `band` defaults to the profiled band for the model's layer count
    (`dsc.BANDS`); pass an explicit `(lo, hi)` for unprofiled models.
    """
    NL = model.config.num_hidden_layers
    if band is None:
        if NL in BANDS:
            band = BANDS[NL]
        else:                                           # proportional heuristic
            lo = round(NL * 23 / 36)
            band = (lo, min(lo + 5, NL - 1))
    attn, _ = capture_band_attention(model, tokenizer, context, question,
                                     answer_prefix, max_ctx)
    agg = dsc_scores(attn, range(band[0], band[1] + 1), pool_k)
    layer_scores = {l: agg.unsqueeze(0) for l in range(NL)}
    return DSCPress(compression_ratio=compression_ratio, n_sink=n_sink,
                    recent_frac=recent_frac, layer_scores=layer_scores)
