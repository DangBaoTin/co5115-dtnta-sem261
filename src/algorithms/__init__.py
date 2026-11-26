"""Pathfinding algorithm implementations registered under the common ``solve`` shape."""

from src.algorithms import aco, astar, hybrid_aco_astar, jps, theta_star
from src.core.result import register_algorithm

register_algorithm("astar", astar.solve)
register_algorithm("jps", jps.solve)
register_algorithm("theta_star", theta_star.solve)
register_algorithm("aco", aco.solve)
register_algorithm("hybrid_aco_astar", hybrid_aco_astar.solve)

__all__ = [
    "aco",
    "astar",
    "hybrid_aco_astar",
    "jps",
    "theta_star",
]
