"""Perplexity evaluation for local causal LMs.

Two methods:

``sliding_window_perplexity``
    Hugging Face's strided sliding-window method from "Perplexity of
    fixed-length models" (https://huggingface.co/docs/transformers/perplexity).
    Context tokens of each window are masked with label ``-100`` and the NLL is
    re-weighted by the number of predicted tokens, exactly as in that guide.
    Use it to compare *weight* compression (quantization, pruning, distillation).

``streaming_perplexity``
    Feeds the sequence chunk by chunk through a KV cache and scores every next
    token, as in StreamingLLM's language-modelling evaluation
    (https://arxiv.org/abs/2309.17453). This is the method that actually
    exercises a compressed / quantized / evicting cache, so use it for KV-cache
    comparisons (``compactpy.models.kv``).
"""

from __future__ import annotations

import math
from typing import Any, Callable

WIKITEXT2 = ("Salesforce/wikitext", "wikitext-2-raw-v1")


def load_wikitext2_ids(tokenizer, split: str = "test", max_tokens: int | None = None):
    """Tokenize WikiText-2 (raw) the way the HF perplexity guide does: ``"\\n\\n".join(texts)``.

    ``max_tokens`` truncates for quick runs; truncated results are NOT comparable
    with published full-test-set numbers.
    """
    from datasets import load_dataset

    data = load_dataset(*WIKITEXT2, split=split)
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids
    if max_tokens is not None:
        ids = ids[:, :max_tokens]
    return ids


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:  # pragma: no cover
        import torch

        return torch.device("cpu")


def sliding_window_perplexity(model, input_ids, max_length: int = 1024, stride: int = 512, show_progress: bool = False) -> dict:
    """HF strided sliding-window perplexity. ``input_ids`` has shape ``[1, seq_len]``."""
    import torch

    if stride > max_length:
        raise ValueError("stride must be <= max_length")
    device = _model_device(model)
    seq_len = input_ids.size(1)

    iterator = range(0, seq_len, stride)
    if show_progress:
        from tqdm.auto import tqdm

        iterator = tqdm(iterator)

    nll_sum = 0.0
    n_tokens = 0
    prev_end_loc = 0
    for begin_loc in iterator:
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # may differ from stride on the last loop
        window = input_ids[:, begin_loc:end_loc].to(device)
        target_ids = window.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            loss = model(window, labels=target_ids).loss

        # The model shifts labels left by one internally, so it scores
        # (valid_tokens - batch_size) positions.
        num_valid = (target_ids != -100).sum().item()
        num_loss_tokens = num_valid - target_ids.size(0)
        nll_sum += loss.float().item() * num_loss_tokens
        n_tokens += num_loss_tokens

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    avg_nll = nll_sum / max(n_tokens, 1)
    return {"perplexity": math.exp(avg_nll), "avg_nll": avg_nll, "tokens_scored": n_tokens,
            "method": "sliding_window", "max_length": max_length, "stride": stride}


def streaming_perplexity(model, input_ids, cache_factory: Callable[[], Any] | None = None, chunk_size: int = 1,
                         show_progress: bool = False) -> dict:
    """Score each token given everything the cache retains, feeding ``chunk_size`` tokens per step.

    ``cache_factory`` returns a fresh transformers ``Cache`` (e.g. a KIVI or
    sink-window cache); ``None`` uses the model's default dynamic cache.
    ``chunk_size=1`` is exact next-token streaming; larger chunks are faster
    but tokens inside a chunk see each other uncompressed.
    """
    import torch
    import torch.nn.functional as F

    from compactpy.models._compat import cache_kwarg, output_cache

    kwarg = cache_kwarg(model)
    device = _model_device(model)
    seq_len = input_ids.size(1)
    cache = cache_factory() if cache_factory is not None else None

    steps = range(0, seq_len - 1, chunk_size)
    if show_progress:
        from tqdm.auto import tqdm

        steps = tqdm(steps)

    nll_sum = 0.0
    n_tokens = 0
    with torch.no_grad():
        for start in steps:
            end = min(start + chunk_size, seq_len - 1)
            chunk = input_ids[:, start:end].to(device)
            targets = input_ids[:, start + 1:end + 1].to(device)
            out = model(chunk, use_cache=True, **({kwarg: cache} if cache is not None else {}))
            cache = output_cache(out)
            logits = out.logits.float()
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            nll_sum += nll.item()
            n_tokens += targets.numel()

    avg_nll = nll_sum / max(n_tokens, 1)
    return {"perplexity": math.exp(avg_nll), "avg_nll": avg_nll, "tokens_scored": n_tokens,
            "method": "streaming", "chunk_size": chunk_size}
