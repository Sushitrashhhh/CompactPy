import sys
from pathlib import Path
import pytest

# Add the project root to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from compactpy.memory.scoring import MemoryScoringEngine

def test_scoring_weights_sum_to_one():
    """
    Tests that the default weights in the MemoryScoringEngine sum to 1.0.
    """
    engine = MemoryScoringEngine()
    total_weight = engine.w_imp + engine.w_util + engine.w_freq + engine.w_rec
    assert total_weight == pytest.approx(1.0), f"Default weights should sum to 1.0, but sum to {total_weight}"

