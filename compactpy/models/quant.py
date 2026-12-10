"""Weight quantization configs for local Hugging Face models (bitsandbytes).

* ``"int8"`` - LLM.int8() (Dettmers et al., 2022, https://arxiv.org/abs/2208.07339):
  vector-wise INT8 matmul with mixed-precision decomposition; activation columns
  whose magnitude exceeds ``llm_int8_threshold`` (paper default 6.0) run in fp16.
  Roughly halves weight memory. It is *slower* than fp16 inference (the paper
  reports 15-23% slower on BLOOM-176B and more on small models), and its
  "no degradation" result was shown at 175B scale; transformers' docs suggest a
  lower threshold may be needed for small models.
* ``"nf4"`` - 4-bit NormalFloat weights (QLoRA, Dettmers et al., 2023) via
  ``load_in_4bit``; about 4x smaller weights.

bitsandbytes lists Turing (T4, sm_75) as the minimum GPU for LLM.int8() and
supports NF4 on older GPUs. Compute dtype defaults to fp16 on GPUs without
native bf16 (e.g. T4) - see :func:`compactpy.models.env.recommended_dtype`.

Requires ``pip install "compactpy[quant]"`` and a CUDA GPU.
"""

from __future__ import annotations

from compactpy.models._deps import require


def bnb_config(mode: str = "int8", *, llm_int8_threshold: float = 6.0, compute_dtype=None, double_quant: bool = True,
               skip_modules: list[str] | None = None):
    """Build a ``transformers.BitsAndBytesConfig`` for ``mode`` in ``{"int8", "nf4", "fp4"}``."""
    require("bitsandbytes", extra="quant")
    from transformers import BitsAndBytesConfig

    from compactpy.models.env import recommended_dtype

    if mode == "int8":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=llm_int8_threshold,
                                  llm_int8_skip_modules=skip_modules)
    if mode in {"nf4", "fp4"}:
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=mode,
                                  bnb_4bit_compute_dtype=compute_dtype or recommended_dtype(),
                                  bnb_4bit_use_double_quant=double_quant, llm_int8_skip_modules=skip_modules)
    raise ValueError(f"unknown mode {mode!r}; expected 'int8', 'nf4' or 'fp4'")
