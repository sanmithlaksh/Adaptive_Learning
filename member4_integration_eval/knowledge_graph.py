"""
Member 4: Knowledge Graph, Evaluation & System Integration
Module: Mathematics Topic Dependency Graph
"""

import networkx as nx
from typing import Dict, Tuple

def build_knowledge_graph() -> nx.DiGraph:
    """Builds directed prerequisite graph for secondary math topics."""
    G = nx.DiGraph()
    G.add_edges_from([
        ("BPT", "Trigonometry"),
        ("Quadrilaterals", "Trigonometry"),
        ("Rational Numbers", "Probability")
    ])
    return G

def validate_learning_path(kg: nx.DiGraph, target_chapter: str, student_mastery: Dict[str, float]) -> Tuple[bool, str]:
    """Ensures prerequisite chapters have mastery >= 0.50 before advancing."""
    prerequisites = list(kg.predecessors(target_chapter)) if target_chapter in kg else []
    for pre in prerequisites:
        if student_mastery.get(pre, 0.0) < 0.50:
            return False, pre
    return True, target_chapter
