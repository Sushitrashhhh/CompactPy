"""A tiny randomly-initialised Qwen3 causal LM for CPU tests (no download)."""

from __future__ import annotations


def tiny_qwen3(num_layers: int = 2, seed: int = 0, vocab: int = 128, head_dim: int = 32):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(config).eval()
    return model


class TinyTokenizer:
    """Just enough of a tokenizer for compactpy.bench on the tiny model."""

    pad_token_id = None
    eos_token_id = 0

    def __init__(self, vocab: int = 128):
        self.vocab = vocab

    def __call__(self, text, return_tensors="pt"):
        import torch

        ids = torch.tensor([[1 + (ord(c) % (self.vocab - 1)) for c in text]])

        class Enc(dict):
            def to(self, device):
                return Enc({k: v.to(device) for k, v in self.items()})

            @property
            def input_ids(self):
                return self["input_ids"]

        return Enc(input_ids=ids, attention_mask=torch.ones_like(ids))
