"""Attention-sink + recent-window KV eviction (StreamingLLM-style), as a transformers cache.

Paper: Xiao et al., "Efficient Streaming Language Models with Attention Sinks",
ICLR 2024, https://arxiv.org/abs/2309.17453. Plain window attention "fails
when the text length surpasses the cache size"; keeping the first few tokens
(attention sinks) plus a recent window keeps a pretrained model stable without
any fine-tuning. It does **not** extend what the model can recall: evicted
tokens are gone ("The context window remains unchanged", streaming-llm FAQ).

Position handling. The paper assigns positions *within the cache*, which on
RoPE models requires re-rotating cached keys after each eviction (the old
``transformers.SinkCache`` did this using RoPE cos/sin passed to
``cache.update``). transformers 5.x attention modules no longer pass cos/sin to
the cache, and ``generate`` tracks positions itself, so this layer keeps each
token's **original** position, the same choice as NVIDIA kvpress's default
``StreamingLLMPress`` (whose docs note full paper fidelity needs an extra key
re-rotation wrapper). Consequence: total stream length must stay within the
model's ``max_position_embeddings``; inside that range it bounds KV memory to
``window_length`` tokens per layer.

Constraints: batch inputs without left-padding (the kept cache is not
contiguous, so padding masks cannot be sliced), full-attention models only.
"""

from __future__ import annotations

from functools import partial

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from compactpy.models.kv.kivi import _require_full_attention


class SinkWindowLayer(CacheLayerMixin):
    """Keeps ``num_sink_tokens`` initial tokens + the most recent tokens, ``window_length`` in total."""

    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(self, window_length: int = 1024, num_sink_tokens: int = 4):
        super().__init__()
        if num_sink_tokens < 0 or window_length <= num_sink_tokens:
            raise ValueError("need 0 <= num_sink_tokens < window_length")
        self.window_length = window_length
        self.num_sink_tokens = num_sink_tokens
        self.cumulative_length = 0  # tokens seen so far; drives position ids (original positions)

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.keys = key_states.new_empty(*key_states.shape[:2], 0, key_states.shape[-1])
        self.values = value_states.new_empty(*value_states.shape[:2], 0, value_states.shape[-1])
        self.is_initialized = True

    def _visible_old(self, query_length: int) -> int:
        """How many cached tokens are attended to when ``query_length`` new tokens arrive."""
        old = 0 if not self.is_initialized else self.keys.shape[-2]
        if old + query_length <= self.window_length or old <= self.num_sink_tokens:
            return old
        recent = max(self.window_length - self.num_sink_tokens - query_length, 0)
        return self.num_sink_tokens + min(recent, old - self.num_sink_tokens)

    def _keep(self, t: torch.Tensor, n_keep: int) -> torch.Tensor:
        """Sinks + the last ``n_keep - num_sink_tokens`` tokens of ``t``."""
        if t.shape[-2] <= n_keep:
            return t
        recent = n_keep - self.num_sink_tokens
        parts = [t[:, :, : self.num_sink_tokens]]
        if recent > 0:
            parts.append(t[:, :, -recent:])
        return torch.cat(parts, dim=-2)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        q_len = key_states.shape[-2]
        n_old = self._visible_old(q_len)
        old_k, old_v = self._keep(self.keys, n_old), self._keep(self.values, n_old)

        keys_out = torch.cat([old_k, key_states], dim=-2)
        values_out = torch.cat([old_v, value_states], dim=-2)

        self.cumulative_length += q_len
        self.keys = self._keep(keys_out, self.window_length)
        self.values = self._keep(values_out, self.window_length)
        return keys_out, values_out

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # Map the retained tokens onto kv indices that end exactly at the new
        # tokens' positions, so the causal mask stays correct within a chunk.
        visible = self._visible_old(query_length)
        return visible + query_length, self.cumulative_length - visible

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.keys = self.values = None
        self.is_initialized = False
        self.cumulative_length = 0

    def nbytes(self) -> int:
        if not self.is_initialized:
            return 0
        return self.keys.numel() * self.keys.element_size() + self.values.numel() * self.values.element_size()


class SinkWindowCache(Cache):
    """A transformers ``Cache`` that bounds every layer to ``window_length`` tokens (sinks + recent)."""

    def __init__(self, window_length: int = 1024, num_sink_tokens: int = 4, config=None):
        self.window_length, self.num_sink_tokens = window_length, num_sink_tokens
        factory = partial(SinkWindowLayer, window_length=window_length, num_sink_tokens=num_sink_tokens)
        factory()
        if config is not None:
            _require_full_attention(config, type(self).__name__)
            n_layers = config.get_text_config(decoder=True).num_hidden_layers
            super().__init__(layers=[factory() for _ in range(n_layers)])
        else:
            super().__init__(layer_class_to_replicate=factory)

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)
