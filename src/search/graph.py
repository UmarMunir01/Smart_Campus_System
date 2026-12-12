"""Campus graph representation, distance calculations, and heuristic validation.

Loads nodes, coordinates, and weighted undirected edges from data/campus_graph.json.
Enforces strict alphabetical neighbor ordering (plain Python sort on node names)
and computes the heuristic scale factor K dynamically from the loaded graph.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.exceptions import UnknownLocationError, ValidationError


class CampusGraph:
    """Undirected weighted campus map supporting BFS, UCS, and A* graph search."""

    def __init__(
        self,
        graph_data: Optional[Dict[str, Any]] = None,
        graph_path: Optional[Path] = None,
    ) -> None:
        """Initialize campus graph from an explicit dictionary or JSON file.

        Args:
            graph_data: Optional in-memory graph dictionary containing 'nodes' and 'edges'.
            graph_path: Optional path to data/campus_graph.json.

        Returns:
            None.
        """
        if graph_data is None:
            project_root = Path(__file__).resolve().parent.parent.parent
            path = graph_path or (project_root / "data" / "campus_graph.json")
            try:
                with open(path, "r", encoding="utf-8") as f:
                    graph_data = json.load(f)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValidationError(
                    f"Failed to load campus graph file '{path}': {exc}"
                ) from exc

        if not isinstance(graph_data, dict):
            raise ValidationError("Campus graph configuration must be a JSON object.")

        self.nodes: Dict[str, Dict[str, Any]] = graph_data.get("nodes", {})
        self.edges: List[Dict[str, Any]] = graph_data.get("edges", [])
        self.adjacency: Dict[str, List[Tuple[str, float]]] = {
            node: [] for node in self.nodes
        }

        for edge in self.edges:
            try:
                u = edge["u"]
                v = edge["v"]
                w = float(edge["weight"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValidationError(
                    f"Malformed edge entry in campus graph: {edge}"
                ) from exc
            if u in self.adjacency and v in self.adjacency:
                self.adjacency[u].append((v, w))
                self.adjacency[v].append((u, w))

        # Sort every node's neighbor list alphabetically by neighbor name
        # Neighbor Ordering Rule: plain Python lexicographical sort on node names
        for u in self.adjacency:
            self.adjacency[u].sort(key=lambda pair: pair[0])

        self.k_scale: Optional[float] = self._compute_heuristic_scale_k()

    def has_node(self, node_name: str) -> bool:
        """Check whether a location node exists in the graph.

        Args:
            node_name: Campus location identifier.

        Returns:
            True if node exists, False otherwise.
        """
        return node_name in self.nodes

    def validate_endpoints(self, origin: str, destination: str) -> None:
        """Verify that both origin and destination exist in the graph.

        Args:
            origin: Starting campus location.
            destination: Target campus location.

        Returns:
            None.

        Raises:
            UnknownLocationError: If either node is unrecognized.
        """
        if not self.has_node(origin):
            raise UnknownLocationError(
                origin, details=f"Valid locations: {sorted(list(self.nodes.keys()))}"
            )
        if not self.has_node(destination):
            raise UnknownLocationError(
                destination, details=f"Valid locations: {sorted(list(self.nodes.keys()))}"
            )

    def get_neighbors(self, node_name: str) -> List[Tuple[str, float]]:
        """Return all adjacent (neighbor_name, edge_weight) pairs sorted alphabetically.

        Args:
            node_name: Campus location identifier.

        Returns:
            Sorted list of (neighbor_name, weight) tuples.
        """
        if node_name not in self.adjacency:
            raise UnknownLocationError(node_name)
        return list(self.adjacency[node_name])

    def euclidean_distance(self, u: str, v: str) -> Optional[float]:
        """Compute straight-line Euclidean distance between two nodes if coordinates exist.

        Args:
            u: First node name.
            v: Second node name.

        Returns:
            Euclidean distance float, or None if coordinates are missing.
        """
        info_u = self.nodes.get(u, {})
        info_v = self.nodes.get(v, {})
        if "x" not in info_u or "y" not in info_u or "x" not in info_v or "y" not in info_v:
            return None
        if info_u["x"] is None or info_u["y"] is None or info_v["x"] is None or info_v["y"] is None:
            return None
        dx = float(info_u["x"]) - float(info_v["x"])
        dy = float(info_u["y"]) - float(info_v["y"])
        return math.sqrt(dx * dx + dy * dy)

    def _compute_heuristic_scale_k(self) -> Optional[float]:
        """Compute heuristic scale K = min_{(u,v) in E} (weight(u,v) / euclidean(u,v)).

        Raw Euclidean distance is inadmissible on this map because some edges have
        weight smaller than geometric distance (e.g. Main_Gate(0,4)-Bus_Stop(0,1):
        distance=3.0, weight=1 -> ratio=1/3). Scaling by minimum ratio K guarantees
        h(n) <= w(u,v) everywhere (admissibility and consistency).

        Args:
            None.

        Returns:
            Minimum positive ratio K as float, or None if coordinates/edges are invalid.
        """
        # Verify every node has valid numeric coordinates
        for node, info in self.nodes.items():
            if (
                "x" not in info
                or "y" not in info
                or info["x"] is None
                or info["y"] is None
            ):
                return None

        if not self.edges:
            return None

        min_ratio: Optional[float] = None
        for edge in self.edges:
            u = edge["u"]
            v = edge["v"]
            w = float(edge["weight"])
            if w <= 0.0:
                return None
            dist = self.euclidean_distance(u, v)
            if dist is None or dist <= 0.0:
                return None
            ratio = w / dist
            if min_ratio is None or ratio < min_ratio:
                min_ratio = ratio

        return min_ratio

    def is_heuristic_suitable(self) -> Tuple[bool, str]:
        """Check whether the scaled straight-line heuristic is valid, admissible, and consistent.

        Args:
            None.

        Returns:
            Tuple of (is_suitable: bool, explanation_message: str).
        """
        for node, info in self.nodes.items():
            if (
                "x" not in info
                or "y" not in info
                or info["x"] is None
                or info["y"] is None
            ):
                return False, f"Missing (x, y) coordinates for node '{node}'."

        if self.k_scale is None or self.k_scale <= 0.0 or math.isnan(self.k_scale):
            return False, "Computed heuristic scale factor K is zero or undefined."

        # Verify triangle-inequality consistency across all edges for every goal
        nodes_list = sorted(self.nodes.keys())
        tol = 1e-9
        for goal in nodes_list:
            h_goal = self.heuristic(goal, goal)
            if abs(h_goal) > tol:
                return False, f"Heuristic at goal '{goal}' is non-zero ({h_goal})."

            for edge in self.edges:
                u, v, w = edge["u"], edge["v"], float(edge["weight"])
                hu = self.heuristic(u, goal)
                hv = self.heuristic(v, goal)
                if hu > w + hv + tol or hv > w + hu + tol:
                    return (
                        False,
                        f"Consistency check failed on edge ({u}, {v}) for goal '{goal}'.",
                    )

        return True, f"Validated admissible & consistent heuristic with K={self.k_scale:.6f}"

    def heuristic(self, u: str, goal: str) -> float:
        """Compute scaled Euclidean heuristic h(u) = K * straight_line_distance(u, goal).

        Args:
            u: Current node name.
            goal: Target destination node name.

        Returns:
            Admissible and consistent heuristic estimate float.
        """
        if self.k_scale is None:
            return 0.0
        dist = self.euclidean_distance(u, goal)
        if dist is None:
            return 0.0
        return self.k_scale * dist
