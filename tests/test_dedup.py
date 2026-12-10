import sys
from pathlib import Path
import pytest

# Add the project root to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from compactpy.compressors.dedup import DeduplicationEngine

@pytest.fixture
def dedup_engine():
    """Pytest fixture to provide a DeduplicationEngine instance."""
    return DeduplicationEngine()

def test_no_duplicates(dedup_engine):
    """Tests that text with no duplicates remains unchanged."""
    text = ["This is a test.", "This is another test."]
    compressed_text, report = dedup_engine.compress(text)
    assert compressed_text == text
    assert report["duplicates_found"] == 0

def test_simple_duplicate(dedup_engine):
    """Tests that a simple duplicate is removed."""
    text = ["This is a test.", "This is a test."]
    compressed_text, report = dedup_engine.compress(text)
    assert compressed_text == ["This is a test."]
    assert report["duplicates_found"] == 1

def test_multiple_duplicates(dedup_engine):
    """Tests that multiple duplicates are removed."""
    text = ["A", "B", "A", "C", "B", "A"]
    compressed_text, report = dedup_engine.compress(text)
    assert compressed_text == ["A", "B", "C"]
    assert report["duplicates_found"] == 3

def test_empty_input(dedup_engine):
    """Tests that an empty input list results in an empty list."""
    text = []
    compressed_text, report = dedup_engine.compress(text)
    assert compressed_text == []
    assert report["duplicates_found"] == 0
