"""Benchmark harness: memory, size, throughput and perplexity for local models.

Requires ``pip install "compactpy[bench]"`` (adds ``datasets`` for WikiText-2).
"""

from compactpy.bench.compare import CompareResult, Variant, compare, compare_text
from compactpy.bench.measure import (
    checkpoint_mb,
    generation_throughput,
    tensor_bytes,
    track_peak_memory,
    weights_mb,
)
from compactpy.bench.perplexity import load_wikitext2_ids, sliding_window_perplexity, streaming_perplexity

__all__ = [
    "CompareResult",
    "Variant",
    "checkpoint_mb",
    "compare",
    "compare_text",
    "generation_throughput",
    "load_wikitext2_ids",
    "sliding_window_perplexity",
    "streaming_perplexity",
    "tensor_bytes",
    "track_peak_memory",
    "weights_mb",
]
