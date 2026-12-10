import sys
from pathlib import Path
import pytest
import networkx as nx

# Add the project root to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from compactpy.graph_memory.graph import GraphMemorySystem

@pytest.fixture
def graph_memory():
    """Pytest fixture to provide a GraphMemorySystem instance."""
    return GraphMemorySystem()

def test_add_relation(graph_memory):
    """Tests that a simple relation can be added to the graph."""
    graph_memory.add_relation("subject", "verb", "object")
    assert ("subject", "object") in graph_memory.graph.edges
    edge_data = graph_memory.graph.get_edge_data("subject", "object")
    assert edge_data["relation"] == "verb"
    assert edge_data["weight"] == 1.0

def test_add_relation_with_weight(graph_memory):
    """Tests that a relation with a custom weight can be added."""
    graph_memory.add_relation("a", "is", "b", weight=0.75)
    assert ("a", "b") in graph_memory.graph.edges
    edge_data = graph_memory.graph.get_edge_data("a", "b")
    assert edge_data["weight"] == 0.75

def test_add_existing_relation_updates_weight(graph_memory):
    """Tests that adding an existing relation updates its weight."""
    graph_memory.add_relation("x", "rel", "y", weight=0.5)
    graph_memory.add_relation("x", "rel", "y", weight=0.9)
    edge_data = graph_memory.graph.get_edge_data("x", "y")
    assert edge_data["weight"] == 0.9

def test_query_neighbors(graph_memory):
    """Tests querying for neighbors of a node."""
    graph_memory.add_relation("alpha", "points_to", "beta")
    graph_memory.add_relation("alpha", "connects_to", "gamma")
    neighbors = list(graph_memory.graph.neighbors("alpha"))
    assert "beta" in neighbors
    assert "gamma" in neighbors
    assert len(neighbors) == 2
