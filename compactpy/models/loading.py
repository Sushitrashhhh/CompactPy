"""Load a local causal LM with explicit attention backend and optional weight quantization."""

from __future__ import annotations

from typing import Any


def load_causal_lm(model_name: str, *, attn: str = "sdpa", quantization: str | Any | None = None, dtype=None,
                   device_map: str | dict | None = "auto", **kwargs):
    """Return ``(model, tokenizer)``.

    ``attn`` is passed as ``attn_implementation``. ``"sdpa"`` (the transformers
    default) lets PyTorch pick the fastest SDPA kernel the GPU supports: on a
    T4 that is the memory-efficient kernel, because FlashAttention/cuDNN
    backends require sm80+. Use :func:`compactpy.models.env.sdpa_backends` to
    see what runs. ``"flash_attention_2"`` needs Ampere or newer.

    ``quantization`` is ``None``, ``"int8"``, ``"nf4"``, ``"fp4"`` or a
    ready-made transformers quantization config.

    ``dtype`` defaults to bf16 on GPUs with native bf16, fp16 on other GPUs
    (e.g. T4) and fp32 on CPU.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from compactpy.models.env import recommended_dtype

    if isinstance(quantization, str):
        from compactpy.models.quant import bnb_config

        quantization = bnb_config(quantization)
    if not torch.cuda.is_available():
        device_map = None if quantization is None else device_map

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation=attn,
        dtype=dtype or recommended_dtype(),
        device_map=device_map,
        quantization_config=quantization,
        **kwargs,
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer
