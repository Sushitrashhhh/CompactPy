"""KV-cache compression for local transformers models.

* :class:`KIVICache` - KIVI 2/4-bit quantization (keys per-channel, values per-token).
* :class:`SinkWindowCache` - attention sinks + recent window eviction (StreamingLLM-style).
"""

from compactpy.models.kv.kivi import KIVICache, KIVILayer
from compactpy.models.kv.sink_window import SinkWindowCache, SinkWindowLayer

__all__ = ["KIVICache", "KIVILayer", "SinkWindowCache", "SinkWindowLayer"]
