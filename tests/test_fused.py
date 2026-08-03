import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from dsc.fused import fused_prefill, selection_from_attention
from dsc.scoring import capture_band_attention


class TinyTokenizer:
    chat_template = None
    bos_token = ""

    def encode(self, text, return_tensors=None, add_special_tokens=False):
        ids = torch.tensor([3 + (ord(ch) % 100) for ch in text], dtype=torch.long)
        return ids.unsqueeze(0) if return_tensors == "pt" else ids.tolist()

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(x)) for x in ids)


def test_fused_mask_is_identical_to_two_pass_reference():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval()
    tokenizer = TinyTokenizer()
    context, question, prefix = "context tokens", "question?", " answer:"
    band = [1, 2]
    fused = fused_prefill(model, tokenizer, context, question, prefix,
                          compression_ratio=0.5, band=band, pool_k=3, max_ctx=100)
    attention, _ = capture_band_attention(model, tokenizer, context, question, prefix, 100)
    reference = selection_from_attention(attention, band, 0.5, 3, 4, 0.25)
    assert torch.equal(fused["selection"].score, reference.score)
    assert torch.equal(fused["selection"].keep_mask, reference.keep_mask)
    expected_cache_length = int(reference.keep_mask.sum()) + (
        fused["original_length"] - fused["context_length"]
    )
    assert fused["cache"].get_seq_length() == expected_cache_length
