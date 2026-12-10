"""Small shims over transformers API churn.

transformers 5.x renamed the ``past_key_values`` argument/attribute to ``cache``
(e.g. 5.27 marks ``past_key_values`` deprecated, to be removed from model
``forward`` in 5.40). Colab's preinstalled version may be older, so CompactPy
picks the name the installed model actually accepts.
"""

from __future__ import annotations

import inspect
from functools import lru_cache


@lru_cache(maxsize=None)
def _forward_cache_kwarg(model_cls) -> str:
    params = inspect.signature(model_cls.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def cache_kwarg(model) -> str:
    """Keyword used to pass a KV cache to ``model(...)`` and ``model.generate(...)``."""
    return _forward_cache_kwarg(type(model))


def output_cache(outputs):
    """The KV cache returned in a model / generate output, whichever attribute name is used."""
    cache = getattr(outputs, "cache", None)
    if cache is None:
        cache = getattr(outputs, "past_key_values", None)
    return cache
