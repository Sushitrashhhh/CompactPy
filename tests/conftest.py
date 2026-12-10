"""Shared pytest configuration.

Markers (declared in pyproject.toml):

* ``gpu``  - skipped unless ``torch.cuda.is_available()``.
* ``slow`` - skipped unless the environment variable ``RUN_SLOW=1`` is set
  (mirrors the convention used by Hugging Face transformers' test-suite).

CI on GitHub-hosted runners is CPU-only, so GPU tests run on Colab via
``notebooks/compactpy_gpu_tests.ipynb``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def pytest_collection_modifyitems(config, items):
    run_slow = os.environ.get("RUN_SLOW", "0").lower() in {"1", "true", "yes"}
    has_cuda = _cuda_available()
    skip_gpu = pytest.mark.skip(reason="needs a CUDA GPU")
    skip_slow = pytest.mark.skip(reason="slow test; set RUN_SLOW=1 to run")
    for item in items:
        if "gpu" in item.keywords and not has_cuda:
            item.add_marker(skip_gpu)
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)
