from types import SimpleNamespace

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3

from dsc.capture import _CAP, capture_eager


def test_chunked_capture_matches_stock_eager_with_attention_mask():
    torch.manual_seed(4)
    module = SimpleNamespace(num_key_value_groups=2, layer_idx=1, training=False)
    query = torch.randn(1, 4, 5, 8)
    key = torch.randn(1, 2, 5, 8)
    value = torch.randn(1, 2, 5, 8)
    mask = torch.full((1, 1, 5, 5), float("-inf"))
    mask = torch.triu(mask, diagonal=1)
    mask[..., 0] = float("-inf")  # a non-causal padding column must also be honored
    mask[..., 0, 0] = 0.0         # avoid an all-masked first row
    expected, weights = qwen3.eager_attention_forward(
        module, query, key, value, mask, 8 ** -0.5
    )
    _CAP.update(on=True, chunk=2, layers={1}, last_by_layer={})
    actual, _ = capture_eager(module, query, key, value, mask, 8 ** -0.5)
    captured = _CAP["last_by_layer"][1]
    _CAP.update(on=False, layers=None, last_by_layer={})
    assert torch.equal(actual, expected)
    assert torch.equal(captured, weights[0, :, -1].float().mean(0))
