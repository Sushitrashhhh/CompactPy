"""Shared, lazily-loaded sentence-transformers models.

Several CompactPy components (semantic dedup, attention-aware compression,
clustering, ranking, hybrid retrieval) embed text with the same model. Before
this module each one constructed its own ``SentenceTransformer``, so a pipeline
using five components held five copies of the weights. ``get_embedding_model``
returns one cached instance per ``(model_name, device)`` pair.

The import of ``sentence_transformers`` (and therefore ``torch``) is deferred
until a model is actually requested, so ``import compactpy`` stays cheap.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=None)
def _load(model_name: str, device: str | None) -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL, device: str | None = None) -> "SentenceTransformer":
    """Return a process-wide shared ``SentenceTransformer`` for ``model_name``.

    The instance is shared, so callers must treat it as read-only (do not
    fine-tune it in place). Pass a different ``device`` to get a separate copy.
    """
    # Normalise to positional args: lru_cache keys f() and f("x") differently.
    return _load(model_name, device)


def clear_embedding_models() -> None:
    """Drop all cached models (e.g. to free memory in long-running processes)."""
    _load.cache_clear()
