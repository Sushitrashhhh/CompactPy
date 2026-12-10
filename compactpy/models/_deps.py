"""Optional-dependency checks with actionable error messages."""

from __future__ import annotations

import importlib.util


def is_available(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def require(module: str, extra: str) -> None:
    """Raise ``ImportError`` naming the CompactPy extra that provides ``module``."""
    if not is_available(module):
        raise ImportError(f"`{module}` is required for this feature. Install it with: pip install \"compactpy[{extra}]\"")
