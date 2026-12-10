"""Model-level compression for *locally run* Hugging Face models.

None of this reduces the tokens sent to a hosted LLM API (that is what
``compactpy.compressors`` does). It lets a local model hold more context or
fit in less memory:

* ``compactpy.models.kv``    - KIVI KV-cache quantization, sink + window eviction
* ``compactpy.models.quant`` - LLM.int8() / NF4 weight quantization (bitsandbytes)
* ``compactpy.models.env``   - GPU / SDPA backend introspection
* :func:`load_causal_lm`     - loader with explicit attention backend and quantization

Install with ``pip install "compactpy[models]"`` (``[quant]`` for bitsandbytes).
"""

from compactpy.models._compat import cache_kwarg, output_cache
from compactpy.models.loading import load_causal_lm

__all__ = ["cache_kwarg", "load_causal_lm", "output_cache"]
