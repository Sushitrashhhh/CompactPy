"""Memory, size and throughput measurements.

Method notes (sources):

* Peak GPU memory: ``torch.cuda.reset_peak_memory_stats()`` before the run, then
  ``max_memory_allocated()`` (tensors) and ``max_memory_reserved()`` (what the
  caching allocator holds, closer to what ``nvidia-smi`` shows).
  https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management
* Timing: CUDA kernels run asynchronously, so ``torch.cuda.synchronize()`` is
  called before reading the clock.
  https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution
"""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import contextmanager
from typing import Any, Iterator

MB = 1024 ** 2


def _cuda():
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    return torch if torch.cuda.is_available() else None


def synchronize() -> None:
    torch = _cuda()
    if torch is not None:
        torch.cuda.synchronize()


@contextmanager
def track_peak_memory() -> Iterator[dict]:
    """Context manager filling a dict with peak CUDA memory (MB); values are ``None`` on CPU.

    ``peak_allocated_mb`` counts every live tensor in the process (including
    other models still on the GPU); ``peak_over_baseline_mb`` subtracts what was
    already allocated on entry, i.e. the memory this run itself added.
    """
    stats: dict[str, float | None] = {"peak_allocated_mb": None, "peak_reserved_mb": None,
                                      "baseline_allocated_mb": None, "peak_over_baseline_mb": None}
    torch = _cuda()
    if torch is not None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stats["baseline_allocated_mb"] = torch.cuda.memory_allocated() / MB
    try:
        yield stats
    finally:
        if torch is not None:
            torch.cuda.synchronize()
            stats["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / MB
            stats["peak_reserved_mb"] = torch.cuda.max_memory_reserved() / MB
            stats["peak_over_baseline_mb"] = stats["peak_allocated_mb"] - stats["baseline_allocated_mb"]


def tensor_bytes(obj: Any, _seen: set[int] | None = None) -> int:
    """Total bytes of all tensors reachable from ``obj`` (lists, tuples, dicts, object attributes).

    Used to size KV caches of any class without knowing its internals.
    """
    import torch

    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple, set)):
        return sum(tensor_bytes(o, seen) for o in obj)
    if isinstance(obj, dict):
        return sum(tensor_bytes(o, seen) for o in obj.values())
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return sum(tensor_bytes(o, seen) for o in vars(obj).values())
    return 0


def weights_mb(model) -> float:
    """In-memory size of parameters + buffers (MB). Packed 4/8-bit params count at their packed size."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    return total / MB


def checkpoint_mb(model) -> float:
    """Size on disk of ``model.save_pretrained`` (safetensors) in MB. Writes to a temporary directory."""
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        return sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(tmp) for f in files) / MB


def generation_throughput(model, tokenizer, prompt: str, max_new_tokens: int = 64, warmup: int = 1, repeats: int = 3,
                          cache_factory=None, **generate_kwargs) -> dict:
    """Greedy-decode ``max_new_tokens``; report end-to-end throughput (prefill included) and peak memory.

    ``min_new_tokens`` is pinned to ``max_new_tokens`` so every variant generates
    the same number of tokens. ``cache_factory`` returns a fresh ``Cache`` per run.
    """
    import torch

    from compactpy.models._compat import cache_kwarg, output_cache

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    kwargs = dict(max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens, do_sample=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        kwargs["pad_token_id"] = tokenizer.eos_token_id
    kwargs.update(generate_kwargs)

    def run():
        extra = {cache_kwarg(model): cache_factory()} if cache_factory is not None else {}
        with torch.no_grad():
            return model.generate(**inputs, **kwargs, **extra, return_dict_in_generate=True)

    for _ in range(warmup):
        run()

    times, new_tokens, cache_mb = [], 0, None
    with track_peak_memory() as mem:
        for _ in range(repeats):
            synchronize()
            t0 = time.perf_counter()
            out = run()
            synchronize()
            times.append(time.perf_counter() - t0)
            new_tokens = out.sequences.shape[1] - inputs["input_ids"].shape[1]
            cache = output_cache(out)
            if cache is not None:
                cache_mb = tensor_bytes(cache) / MB
    best = min(times)
    return {
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "new_tokens": int(new_tokens),
        "latency_s": best,
        "tokens_per_sec": new_tokens / best if best > 0 else float("nan"),
        "kv_cache_mb": cache_mb,
        **mem,
    }
