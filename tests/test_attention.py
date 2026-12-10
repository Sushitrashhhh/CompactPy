import sys
from pathlib import Path
import pytest
import numpy as np

# Add the project root to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from compactpy.compressors.attention import AttentionAwareCompressor

@pytest.fixture
def compressor():
    """Pytest fixture to provide an AttentionAwareCompressor instance."""
    return AttentionAwareCompressor()

def test_cosine_similarity_identical_vectors(compressor):
    """Tests that identical vectors have a cosine similarity of 1.0."""
    v = np.array([1, 2, 3])
    assert AttentionAwareCompressor._cosine_similarity(v, v) == pytest.approx(1.0)

def test_cosine_similarity_orthogonal_vectors(compressor):
    """Tests that orthogonal vectors have a cosine similarity of 0.0."""
    v1 = np.array([1, 0])
    v2 = np.array([0, 1])
    assert AttentionAwareCompressor._cosine_similarity(v1, v2) == pytest.approx(0.0)

def test_cosine_similarity_opposite_vectors(compressor):
    """Tests that opposite vectors have a cosine similarity of -1.0."""
    v1 = np.array([1, 2, 3])
    v2 = np.array([-1, -2, -3])
    assert AttentionAwareCompressor._cosine_similarity(v1, v2) == pytest.approx(-1.0)

def test_compression_with_budget(compressor):
    """
    Tests the compression logic with a token budget.
    This is a more complex test that requires mocking the model's encode function
    to avoid downloading the model during testing.
    """
    # Mock documents and query
    documents = ["The cat sat on the mat.", "The dog chased the ball.", "A bird flew high."]
    query = "feline"
    
    # Mock embeddings
    mock_embeddings = {
        "The cat sat on the mat.": np.array([0.9, 0.1, 0.1]),
        "The dog chased the ball.": np.array([0.1, 0.9, 0.1]),
        "A bird flew high.": np.array([0.1, 0.1, 0.9]),
        "feline": np.array([0.8, 0.2, 0.1]),
    }
    
    # Mock model. Replace `compressor.model` on this instance instead of patching
    # `encode` in place: the SentenceTransformer is shared process-wide, so an
    # in-place patch would leak into every other test.
    class MockModel:
        def encode(self, texts, **kwargs):  # accepts convert_to_numpy=True like the real API
            if isinstance(texts, list):
                return np.array([mock_embeddings[t] for t in texts])
            return mock_embeddings[texts]

    compressor.model = MockModel()

    # Budget (in tiktoken tokens, as the compressor counts) fits the query plus
    # the most similar document only.
    from compactpy.token_utils import count_tokens
    token_budget = count_tokens(query) + count_tokens(documents[0])
    
    compressed_text, report = compressor.compress(documents, query, token_budget)
    
    # The most similar document to "feline" should be "The cat sat on the mat."
    assert len(compressed_text) == 1
    assert compressed_text[0] == "The cat sat on the mat."
    assert report["final_tokens"] <= token_budget
