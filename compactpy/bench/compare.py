"""Side-by-side comparison of an original model and compressed variants.

``compare(orig_model, compressed_model, tokenizer=tok)`` measures, for each variant:

* ``weights_mb``      - parameter + buffer bytes held in memory
* ``checkpoint_mb``   - ``save_pretrained`` size on disk (opt-in, ``checkpoint=True``)
* ``peak_alloc_mb``   - peak CUDA memory while generating, all live tensors (``None`` on CPU)
* ``peak_extra_mb``   - peak memory added by the run itself (activations + KV cache)
* ``tokens_per_sec``  - end-to-end greedy generation throughput (prefill included)
* ``kv_cache_mb``     - bytes held by the KV cache after generation
* ``perplexity``      - WikiText-2 (or a supplied ``eval_ids``) perplexity, plus delta vs the first variant

KV-cache variants (``Variant(..., cache_factory=...)``) are scored with
``streaming_perplexity`` so the compressed cache is actually exercised; if any
variant has a cache factory, all variants use streaming perplexity so the
numbers are comparable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from compactpy.bench import measure
from compactpy.bench.perplexity import load_wikitext2_ids, sliding_window_perplexity, streaming_perplexity

DEFAULT_PROMPT = (
    "The engineering team was asked to reduce the memory used by the retrieval service. "
    "They started by profiling the context window and found that"
)


@dataclass
class Variant:
    """One model configuration to benchmark."""

    name: str
    model: Any
    cache_factory: Callable[[], Any] | None = None
    generate_kwargs: dict = field(default_factory=dict)


@dataclass
class CompareResult:
    rows: list[dict]

    def to_markdown(self) -> str:
        cols = ["variant", "weights_mb", "checkpoint_mb", "peak_alloc_mb", "peak_extra_mb", "tokens_per_sec", "kv_cache_mb",
                "perplexity", "ppl_delta"]
        cols = [c for c in cols if any(r.get(c) is not None for r in self.rows)]
        fmt = lambda v: "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in self.rows]
        return "\n".join(lines)

    def to_json(self, path: str | None = None) -> str:
        text = json.dumps(self.rows, indent=2, default=str)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.to_markdown()


def _as_variant(obj, index: int) -> Variant:
    if isinstance(obj, Variant):
        return obj
    return Variant(name="original" if index == 0 else f"compressed_{index}", model=obj)


def compare(*models, tokenizer, prompt: str = DEFAULT_PROMPT, max_new_tokens: int = 64, repeats: int = 3,
            perplexity: bool = True, eval_ids=None, ppl_max_tokens: int | None = 4096, max_length: int = 1024,
            stride: int = 512, streaming_chunk: int = 1, checkpoint: bool = False, verbose: bool = True) -> CompareResult:
    """Benchmark ``models`` (bare models or :class:`Variant`) and print a table; first one is the baseline.

    ``ppl_max_tokens`` truncates WikiText-2 for speed (default 4096 tokens). Set
    it to ``None`` for the full test split; truncated numbers are only
    comparable with each other, not with published results.
    """
    variants = [_as_variant(m, i) for i, m in enumerate(models)]
    if len(variants) < 1:
        raise ValueError("pass at least one model")
    use_streaming = any(v.cache_factory is not None for v in variants)
    if perplexity and eval_ids is None:
        eval_ids = load_wikitext2_ids(tokenizer, max_tokens=ppl_max_tokens)

    rows = []
    for v in variants:
        row: dict[str, Any] = {"variant": v.name, "weights_mb": measure.weights_mb(v.model)}
        if checkpoint:
            row["checkpoint_mb"] = measure.checkpoint_mb(v.model)
        gen = measure.generation_throughput(v.model, tokenizer, prompt, max_new_tokens=max_new_tokens, repeats=repeats,
                                            cache_factory=v.cache_factory, **v.generate_kwargs)
        row.update(tokens_per_sec=gen["tokens_per_sec"], latency_s=gen["latency_s"], kv_cache_mb=gen["kv_cache_mb"],
                   peak_alloc_mb=gen["peak_allocated_mb"], peak_reserved_mb=gen["peak_reserved_mb"],
                   peak_extra_mb=gen["peak_over_baseline_mb"])
        if perplexity:
            if use_streaming:
                ppl = streaming_perplexity(v.model, eval_ids, cache_factory=v.cache_factory, chunk_size=streaming_chunk)
            else:
                ppl = sliding_window_perplexity(v.model, eval_ids, max_length=max_length, stride=stride)
            row["perplexity"] = ppl["perplexity"]
            row["ppl_method"] = ppl["method"]
        rows.append(row)

    if perplexity and rows:
        base = rows[0]["perplexity"]
        for r in rows:
            r["ppl_delta"] = r["perplexity"] - base

    result = CompareResult(rows)
    if verbose:
        print(result.to_markdown())
    return result


def compare_text(original, compressed, model_name: str = "gpt-4") -> dict:
    """Token-level comparison for CompactPy's text compressors (tiktoken counts)."""
    from compactpy.token_utils import calculate_savings

    join = lambda x: x if isinstance(x, str) else " ".join(x)  # noqa: E731
    return calculate_savings(join(original), join(compressed), model_name=model_name)
