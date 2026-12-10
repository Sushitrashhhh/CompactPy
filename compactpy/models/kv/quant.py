"""Asymmetric group quantization + bit packing used by the KIVI cache.

KIVI (Liu et al., 2024, https://arxiv.org/abs/2402.02750) quantizes with
round-to-nearest asymmetric min/max scaling::

    s = (max - min) / (2**B - 1),   z = min,   q = round((x - z) / s),   x_hat = q * s + z

* **keys are quantized per-channel**: each channel gets its own (s, z) over a
  group of ``G`` consecutive *tokens*;
* **values are quantized per-token**: each token gets its own (s, z) over a
  group of ``G`` consecutive *channels*.

Codes are packed ``8 // nbits`` per ``uint8`` along the last dimension, so the
packed tensors are genuinely ``nbits/16`` the size of fp16 storage (plus the
scale/zero overhead of 2 values per group).
"""

from __future__ import annotations

import torch

SUPPORTED_BITS = (2, 4, 8)


def _check_bits(nbits: int) -> None:
    if nbits not in SUPPORTED_BITS:
        raise ValueError(f"nbits must be one of {SUPPORTED_BITS}, got {nbits}")


def pack(codes: torch.Tensor, nbits: int) -> torch.Tensor:
    """Pack integer codes in ``[0, 2**nbits)`` along the last dim into uint8."""
    _check_bits(nbits)
    per_byte = 8 // nbits
    if codes.shape[-1] % per_byte:
        raise ValueError(f"last dim {codes.shape[-1]} must be divisible by {per_byte} to pack {nbits}-bit codes")
    codes = codes.to(torch.uint8).reshape(*codes.shape[:-1], -1, per_byte)
    packed = torch.zeros(codes.shape[:-1], dtype=torch.uint8, device=codes.device)
    for i in range(per_byte):
        packed |= codes[..., i] << (i * nbits)
    return packed


def unpack(packed: torch.Tensor, nbits: int) -> torch.Tensor:
    """Inverse of :func:`pack`; returns uint8 codes with last dim multiplied by ``8 // nbits``."""
    _check_bits(nbits)
    per_byte = 8 // nbits
    mask = (1 << nbits) - 1
    parts = [(packed >> (i * nbits)) & mask for i in range(per_byte)]
    return torch.stack(parts, dim=-1).reshape(*packed.shape[:-1], -1)


def quantize_last_dim(x: torch.Tensor, nbits: int, group_size: int):
    """Quantize ``x`` in groups of ``group_size`` along its last dim.

    Returns ``(packed, scale, zero)`` where scale/zero have shape
    ``[..., last_dim // group_size, 1]`` and keep ``x``'s dtype.
    """
    _check_bits(nbits)
    *lead, d = x.shape
    if d % group_size:
        raise ValueError(f"dim {d} must be divisible by group_size {group_size}")
    xg = x.reshape(*lead, d // group_size, group_size).float()
    mn = xg.amin(dim=-1, keepdim=True)
    mx = xg.amax(dim=-1, keepdim=True)
    qmax = (1 << nbits) - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-8)
    codes = torch.round((xg - mn) / scale).clamp_(0, qmax).reshape(*lead, d)
    return pack(codes, nbits), scale.to(x.dtype), mn.to(x.dtype)


def dequantize_last_dim(packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, nbits: int,
                        group_size: int, dtype: torch.dtype) -> torch.Tensor:
    codes = unpack(packed, nbits)
    *lead, d = codes.shape
    xg = codes.reshape(*lead, d // group_size, group_size).to(dtype)
    return (xg * scale.to(dtype) + zero.to(dtype)).reshape(*lead, d)


# --- KIVI-specific layouts -------------------------------------------------
# Cache tensors are [batch, heads, tokens, head_dim].


def quantize_keys_per_channel(k: torch.Tensor, nbits: int, group_size: int):
    """Per-channel key quantization over groups of ``group_size`` tokens.

    ``k`` is ``[B, H, T, D]`` with ``T % group_size == 0``. Transposing to
    ``[B, H, D, T]`` makes the token axis last, so each (channel, token-group)
    gets its own scale/zero.
    """
    return quantize_last_dim(k.transpose(-1, -2).contiguous(), nbits, group_size)


def dequantize_keys_per_channel(packed, scale, zero, nbits: int, group_size: int, dtype) -> torch.Tensor:
    return dequantize_last_dim(packed, scale, zero, nbits, group_size, dtype).transpose(-1, -2)


def quantize_values_per_token(v: torch.Tensor, nbits: int, group_size: int):
    """Per-token value quantization over groups of ``group_size`` channels. ``v`` is ``[B, H, T, D]``."""
    return quantize_last_dim(v, nbits, group_size)


def dequantize_values_per_token(packed, scale, zero, nbits: int, group_size: int, dtype) -> torch.Tensor:
    return dequantize_last_dim(packed, scale, zero, nbits, group_size, dtype)
