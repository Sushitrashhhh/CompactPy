import sys
import types

import pytest

from compactpy import _embeddings


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    created = []

    class FakeST:
        def __init__(self, name, device=None):
            created.append((name, device))

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    _embeddings.clear_embedding_models()
    yield created
    _embeddings.clear_embedding_models()


def test_model_is_loaded_once_and_shared(fake_sentence_transformers):
    a = _embeddings.get_embedding_model()
    b = _embeddings.get_embedding_model("all-MiniLM-L6-v2")
    assert a is b
    assert fake_sentence_transformers == [("all-MiniLM-L6-v2", None)]


def test_components_share_one_instance(fake_sentence_transformers):
    from compactpy.compressors.attention import AttentionAwareCompressor
    from compactpy.compressors.semantic import SemanticCompressor
    from compactpy.retrieval import HybridRetrievalEngine

    a = AttentionAwareCompressor()
    s = SemanticCompressor()
    h = HybridRetrievalEngine()
    assert a.model is s.model is h.dense_model
    assert len(fake_sentence_transformers) == 1


def test_import_compactpy_does_not_import_torch():
    import subprocess

    code = "import sys, compactpy, compactpy.compressors; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
