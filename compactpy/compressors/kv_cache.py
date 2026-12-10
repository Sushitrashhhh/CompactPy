"""Legacy location for KV-cache compression.

The real implementations live in :mod:`compactpy.models.kv` (they need torch
and transformers): ``KIVICache`` and ``SinkWindowCache``. They are re-exported
here lazily so ``import compactpy.compressors`` never imports torch.
"""

_LAZY = {"KIVICache", "SinkWindowCache"}


def __getattr__(name):
    if name in _LAZY:
        from compactpy.models import kv

        return getattr(kv, name)
    raise AttributeError(name)


class KVCacherPruner:
    """Deprecated placeholder kept for backwards compatibility.

    Use :class:`compactpy.models.kv.KIVICache` or
    :class:`compactpy.models.kv.SinkWindowCache` instead.
    """

    def prune(self, cache, max_entries: int | None = None):
        return cache