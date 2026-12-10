"""KIVI: tuning-free asymmetric 2/4-bit KV-cache quantization, as a transformers cache.

Paper: Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV
Cache", ICML 2024, https://arxiv.org/abs/2402.02750. Defaults follow the paper:
group size ``G = 32``, residual length ``R = 128``.

What this implements, and how it differs from ``transformers.QuantizedCache``:

* **Keys per-channel, values per-token** (the paper's central finding). The
  built-in cache quantizes keys and values with one shared scheme, and its own
  docstring says this is "in contrast to what was described in the paper".
* **Streaming, append-only quantization.** Keys collect in a full-precision
  residual; each time it reaches ``R`` tokens, those ``R`` tokens (``R/G``
  token-groups) are quantized and appended. Values keep the most recent ``R``
  tokens in full precision in a FIFO; older tokens are quantized per-token as
  they leave it. Already-quantized data is never re-quantized; the built-in
  cache instead dequantizes and re-quantizes the whole cache at every flush.
* Codes are bit-packed into ``uint8`` (4 per byte at 2-bit, 2 per byte at 4-bit).

Limits (pure PyTorch, no fused kernels): storage shrinks, but each decoding
step dequantizes the stored cache of the layer being computed, so it is slower
than an fp16 cache. KIVI's reported speedups come from its custom CUDA kernels.
"""

from __future__ import annotations

from functools import partial

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from compactpy.models.kv import quant


class KIVILayer(CacheLayerMixin):
    """One decoder layer's KIVI cache. Tensors are ``[batch, kv_heads, tokens, head_dim]``."""

    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(self, nbits: int = 2, group_size: int = 32, residual_length: int = 128):
        super().__init__()
        quant._check_bits(nbits)
        if residual_length % group_size:
            raise ValueError("residual_length must be a multiple of group_size (KIVI flushes whole key groups)")
        if group_size % (8 // nbits):
            raise ValueError(f"group_size must be a multiple of {8 // nbits} to pack {nbits}-bit codes")
        self.nbits = nbits
        self.group_size = group_size
        self.residual_length = residual_length
        self.cumulative_length = 0
        self._clear_quantized()

    def _clear_quantized(self) -> None:
        self.qk = self.qk_scale = self.qk_zero = None  # keys: [B, H, D, Tq/per_byte], scales [B, H, D, Tq/G, 1]
        self.qv = self.qv_scale = self.qv_zero = None  # values: [B, H, Tq, D/per_byte], scales [B, H, Tq, D/G, 1]

    # -- CacheLayerMixin API ------------------------------------------------
    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        if value_states.shape[-1] % self.group_size:
            raise ValueError(f"head_dim {value_states.shape[-1]} must be divisible by group_size {self.group_size}")
        self.keys = key_states.new_empty(*key_states.shape[:2], 0, key_states.shape[-1])
        self.values = value_states.new_empty(*value_states.shape[:2], 0, value_states.shape[-1])
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.cumulative_length += key_states.shape[-2]

        # 1. States visible to attention this step: dequantized history + fp residual + new tokens.
        keys_out = torch.cat([*self._dequantized_keys(), self.keys, key_states], dim=-2)
        values_out = torch.cat([*self._dequantized_values(), self.values, value_states], dim=-2)

        # 2. Keys: flush whole multiples of R from the residual (per-channel groups of G tokens).
        res_k = torch.cat([self.keys, key_states], dim=-2)
        n_flush = (res_k.shape[-2] // self.residual_length) * self.residual_length
        if n_flush:
            self._append_keys(res_k[:, :, :n_flush])
        self.keys = res_k[:, :, n_flush:]

        # 3. Values: FIFO of the R most recent tokens; older ones are quantized per-token.
        res_v = torch.cat([self.values, value_states], dim=-2)
        n_flush = max(res_v.shape[-2] - self.residual_length, 0)
        if n_flush:
            self._append_values(res_v[:, :, :n_flush])
        self.values = res_v[:, :, n_flush:]

        return keys_out, values_out

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.cumulative_length + query_length, 0

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.keys = self.values = None
        self.is_initialized = False
        self.cumulative_length = 0
        self._clear_quantized()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if not self.is_initialized:
            return
        idx = beam_idx.to(self.device)
        for name in ("keys", "values", "qk", "qk_scale", "qk_zero", "qv", "qv_scale", "qv_zero"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.index_select(0, idx))

    def offload(self):
        self._move("cpu")

    def prefetch(self):
        if self.is_initialized and self.keys.device != self.device:
            self._move(self.device)

    # -- internals ----------------------------------------------------------
    def _move(self, device) -> None:
        if not self.is_initialized:
            return
        for name in ("keys", "values", "qk", "qk_scale", "qk_zero", "qv", "qv_scale", "qv_zero"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.to(device, non_blocking=True))

    def _append_keys(self, k: torch.Tensor) -> None:
        packed, scale, zero = quant.quantize_keys_per_channel(k, self.nbits, self.group_size)
        if self.qk is None:
            self.qk, self.qk_scale, self.qk_zero = packed, scale, zero
        else:
            self.qk = torch.cat([self.qk, packed], dim=-1)
            self.qk_scale = torch.cat([self.qk_scale, scale], dim=-2)
            self.qk_zero = torch.cat([self.qk_zero, zero], dim=-2)

    def _append_values(self, v: torch.Tensor) -> None:
        packed, scale, zero = quant.quantize_values_per_token(v, self.nbits, self.group_size)
        if self.qv is None:
            self.qv, self.qv_scale, self.qv_zero = packed, scale, zero
        else:
            self.qv = torch.cat([self.qv, packed], dim=-2)
            self.qv_scale = torch.cat([self.qv_scale, scale], dim=-3)
            self.qv_zero = torch.cat([self.qv_zero, zero], dim=-3)

    def _dequantized_keys(self) -> list[torch.Tensor]:
        if self.qk is None:
            return []
        return [quant.dequantize_keys_per_channel(self.qk, self.qk_scale, self.qk_zero, self.nbits, self.group_size,
                                                  self.dtype)]

    def _dequantized_values(self) -> list[torch.Tensor]:
        if self.qv is None:
            return []
        return [quant.dequantize_values_per_token(self.qv, self.qv_scale, self.qv_zero, self.nbits, self.group_size,
                                                  self.dtype)]

    @property
    def quantized_tokens(self) -> tuple[int, int]:
        """(#keys, #values) currently stored in quantized form."""
        k = 0 if self.qk is None else self.qk.shape[-1] * (8 // self.nbits)
        v = 0 if self.qv is None else self.qv.shape[-2]
        return k, v

    def nbytes(self) -> int:
        total = 0
        for name in ("keys", "values", "qk", "qk_scale", "qk_zero", "qv", "qv_scale", "qv_zero"):
            t = getattr(self, name)
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class KIVICache(Cache):
    """A transformers ``Cache`` whose every layer is a :class:`KIVILayer`.

    Example::

        cache = KIVICache(nbits=2)                       # KIVI-2, G=32, R=128
        out = model.generate(**inputs, past_key_values=cache, max_new_tokens=256)

    (On transformers versions that renamed the argument, pass ``cache=`` instead;
    :func:`compactpy.models.cache_kwarg` returns the right name.)

    Only models whose layers are all full attention are supported (same
    restriction as ``transformers.QuantizedCache``).
    """

    def __init__(self, nbits: int = 2, group_size: int = 32, residual_length: int = 128, config=None):
        self.nbits, self.group_size, self.residual_length = nbits, group_size, residual_length
        factory = partial(KIVILayer, nbits=nbits, group_size=group_size, residual_length=residual_length)
        factory()  # validate arguments eagerly
        if config is not None:
            _require_full_attention(config, type(self).__name__)
            n_layers = config.get_text_config(decoder=True).num_hidden_layers
            super().__init__(layers=[factory() for _ in range(n_layers)])
        else:
            super().__init__(layer_class_to_replicate=factory)

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)


def _require_full_attention(config, name: str) -> None:
    text = config.get_text_config(decoder=True)
    layer_types = getattr(text, "layer_types", None) or []
    bad = set(layer_types) - {"full_attention"}
    if bad:
        raise ValueError(f"{name} supports only full-attention models; found layer types {bad}")
