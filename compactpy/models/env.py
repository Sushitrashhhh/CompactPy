"""Hardware / backend introspection for local models.

Why this exists: on a Colab T4 (compute capability 7.5) PyTorch's
``scaled_dot_product_attention`` cannot use the FlashAttention or cuDNN
backends (both gated to sm80+ in ``sdp_utils.cpp``) and falls back to the
memory-efficient or math kernels. Rather than hard-coding that rule,
:func:`sdpa_backends` *tries* each backend on a tiny input so the report is
always true for the installed torch build and GPU.
"""

from __future__ import annotations

import platform


def _torch():
    import torch

    return torch


def gpu_info() -> dict:
    """GPU name, compute capability, memory and native bf16 support (empty values on CPU)."""
    torch = _torch()
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": None,
        "compute_capability": None,
        "total_memory_gb": None,
        "bf16_native": False,
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:  # pragma: no cover
        info["transformers"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["total_memory_gb"] = round(props.total_memory / 1024 ** 3, 2)
        info["bf16_native"] = bf16_native()
    return info


def bf16_native() -> bool:
    """True only if the GPU computes bf16 natively (not via emulation).

    ``torch.cuda.is_bf16_supported()`` defaults to ``including_emulation=True``
    and can report True on pre-Ampere GPUs, so emulation is excluded here.
    """
    torch = _torch()
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # older torch without the argument
        return torch.cuda.get_device_capability(0) >= (8, 0)


def recommended_dtype():
    """bf16 on GPUs with native bf16, fp16 on other CUDA GPUs (e.g. T4), fp32 on CPU."""
    torch = _torch()
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if bf16_native() else torch.float16


def sdpa_backends(dtype=None, batch: int = 1, heads: int = 8, seq_len: int = 256, head_dim: int = 64,
                  is_causal: bool = True) -> dict[str, bool]:
    """Which SDPA backends actually execute for this shape/dtype on this machine."""
    torch = _torch()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import warnings

    import torch.nn.functional as F

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = dtype or recommended_dtype()
    q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    names = ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"]
    result = {}
    for name in names:
        backend = getattr(SDPBackend, name, None)
        if backend is None:
            continue
        try:
            # Unusable backends emit a UserWarning per reason before raising; the result dict is the report.
            with warnings.catch_warnings(), sdpa_kernel(backend):
                warnings.simplefilter("ignore", UserWarning)
                F.scaled_dot_product_attention(q, q, q, is_causal=is_causal)
            result[name.lower()] = True
        except RuntimeError:
            result[name.lower()] = False
    return result


def environment_report() -> str:
    """Human-readable summary to print at the top of every benchmark/notebook run."""
    info = gpu_info()
    lines = [f"{k}: {v}" for k, v in info.items()]
    try:
        backends = sdpa_backends()
        lines.append("sdpa backends usable: " + ", ".join(k for k, ok in backends.items() if ok))
    except Exception as exc:  # pragma: no cover - diagnostics only
        lines.append(f"sdpa backends: could not probe ({exc})")
    return "\n".join(lines)
