"""Structured step-by-step traversal trace recorder for 2D, 3D, and FPP visualization.

Captures uniform snapshots across all graph search algorithms (BFS, UCS, A*, DFS,
DLS, IDS, Bidirectional BFS, Greedy Best-First, RBFS) without altering algorithm
semantics, neighbor ordering, tie-breaking, or RouteResult outputs.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.search.graph import CampusGraph


class SearchTraceRecorder:
    """Collects per-step search state snapshots from any graph traversal algorithm."""

    def __init__(
        self,
        graph: CampusGraph,
        origin: str,
        destination: str,
        algorithm: str,
    ) -> None:
        """Initialize trace recorder with fixed graph topology and endpoint coordinates.

        Args:
            graph: Loaded CampusGraph instance (unchanged).
            origin: Starting node name.
            destination: Goal node name.
            algorithm: Human-readable algorithm label.

        Returns:
            None.
        """
        self.graph = graph
        self.origin = origin
        self.destination = destination
        self.algorithm = algorithm
        self.steps: List[Dict[str, Any]] = []
        self._node_names: List[str] = sorted(graph.nodes.keys())
        self._base_h: Dict[str, float] = {
            name: round(float(graph.heuristic(name, destination)), 4)
            for name in self._node_names
        }
        self._g: Dict[str, Optional[float]] = {name: None for name in self._node_names}
        self._f: Dict[str, Optional[float]] = {name: None for name in self._node_names}
        self._depth: Dict[str, Optional[int]] = {name: None for name in self._node_names}
        self._parent: Dict[str, Optional[str]] = {name: None for name in self._node_names}
        self._visit_order: Dict[str, Optional[int]] = {name: None for name in self._node_names}
        self._visit_counter = 0

    def record_trivial_route(self, origin: str, note: str) -> None:
        """Record init and goal steps for a zero-hop same-node route.

        Args:
            origin: Start and goal node name.
            note: Human-readable explanation.

        Returns:
            None.
        """
        self.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
        self.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Start at {origin}.",
        )
        self.set_node_metrics(origin, mark_visited=True)
        self.record_step(
            phase="goal",
            current_node=origin,
            frontier=[],
            visited=[origin],
            path=[origin],
            note=note,
        )

    def reset_tracking(self) -> None:
        """Reset transient per-node metrics (used between iterative deepening passes).

        Args:
            None.

        Returns:
            None.
        """
        for name in self._node_names:
            self._g[name] = None
            self._f[name] = None
            self._depth[name] = None
            self._parent[name] = None
            self._visit_order[name] = None
        self._visit_counter = 0

    def set_node_metrics(
        self,
        node: str,
        *,
        g: Optional[float] = None,
        f: Optional[float] = None,
        depth: Optional[int] = None,
        parent: Optional[str] = None,
        mark_visited: bool = False,
    ) -> None:
        """Update live traversal metrics for a single node.

        Args:
            node: Node identifier.
            g: Optional cumulative path cost or hop distance.
            f: Optional evaluation score f(n).
            depth: Optional hop depth from origin.
            parent: Optional predecessor node name.
            mark_visited: If True, assign the next sequential visit_order if unset.

        Returns:
            None.
        """
        if node not in self._g:
            return
        if g is not None:
            self._g[node] = round(float(g), 4)
        if f is not None:
            self._f[node] = round(float(f), 4)
        if depth is not None:
            self._depth[node] = int(depth)
        if parent is not None or node == self.origin:
            self._parent[node] = parent
        if mark_visited and self._visit_order[node] is None:
            self._visit_counter += 1
            self._visit_order[node] = self._visit_counter

    def record_step(
        self,
        *,
        phase: str,
        current_node: Optional[str],
        frontier: Iterable[str],
        visited: Iterable[str],
        path: Optional[Sequence[str]] = None,
        active_edge: Optional[Sequence[str]] = None,
        note: str = "",
    ) -> None:
        """Append a complete immutable step snapshot to self.steps.

        Args:
            phase: One of 'init', 'expand', 'goal', 'cutoff', or 'failed'.
            current_node: Node currently being expanded/inspected, or None.
            frontier: Ordered iterable of frontier node names.
            visited: Ordered iterable of visited/expanded node names.
            path: Active candidate path or final winning path.
            active_edge: Optional 2-element [u, v] pair highlighting edge relaxation.
            note: Concise description of this step.

        Returns:
            None.
        """
        frontier_list = _dedupe_preserve_order(frontier)
        visited_list = _dedupe_preserve_order(visited)
        path_list = list(path) if path else []

        frontier_set = set(frontier_list)
        visited_set = set(visited_list)
        path_set = set(path_list) if phase == "goal" else set()

        node_states: Dict[str, str] = {}
        metrics: Dict[str, Dict[str, Any]] = {}
        for name in self._node_names:
            if name in path_set:
                state = "path"
            elif name in visited_set:
                state = "visited"
            elif name in frontier_set:
                state = "frontier"
            else:
                state = "unvisited"
            node_states[name] = state

            info = self.graph.nodes[name]
            metrics[name] = {
                "x": float(info["x"]) if info.get("x") is not None else 0.0,
                "y": float(info["y"]) if info.get("y") is not None else 0.0,
                "g": self._g[name],
                "h": self._base_h[name],
                "f": self._f[name],
                "depth": self._depth[name],
                "visit_order": self._visit_order[name],
                "parent": self._parent[name],
            }

        self.steps.append(
            {
                "step_index": len(self.steps),
                "algorithm": self.algorithm,
                "phase": phase,
                "current_node": current_node,
                "active_edge": list(active_edge) if active_edge else None,
                "frontier": frontier_list,
                "visited": visited_list,
                "path": path_list,
                "node_states": node_states,
                "metrics": metrics,
                "note": note,
            }
        )


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    """Return unique node names while preserving iteration order.

    Args:
        items: Iterable of node names.

    Returns:
        Deduplicated list of node names.
    """
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def capture_algorithm_trace(
    graph: CampusGraph,
    origin: str,
    destination: str,
    algorithm_name: str,
    depth_limit: int = 4,
) -> List[Dict[str, Any]]:
    """Run the named search algorithm with tracing enabled and return its step_log.

    Args:
        graph: Loaded CampusGraph instance.
        origin: Starting campus node name.
        destination: Target campus node name.
        algorithm_name: Algorithm identifier ('BFS', 'UCS', 'A*', 'DFS', 'DLS',
            'IDS', 'Bidirectional BFS', 'Greedy Best-First', 'RBFS').
        depth_limit: Depth limit for DLS if algorithm_name starts with 'DLS'.

    Returns:
        List of step snapshot dictionaries, or empty list on unsupported name/error.
    """
    from src.common.exceptions import SmartCampusError
    from src.search.astar import astar_search
    from src.search.bfs import bfs_search
    from src.search.comparison import (
        bidirectional_search,
        dfs_search,
        dls_search,
        greedy_best_first_search,
        ids_search,
        rbfs_search,
    )
    from src.search.ucs import ucs_search

    trace_out: List[Dict[str, Any]] = []
    norm = algorithm_name.strip()
    try:
        if norm == "BFS":
            bfs_search(graph, origin, destination, trace_out=trace_out)
        elif norm == "UCS":
            ucs_search(graph, origin, destination, trace_out=trace_out)
        elif norm == "A*":
            astar_search(graph, origin, destination, trace_out=trace_out)
        elif norm == "DFS":
            dfs_search(graph, origin, destination, trace_out=trace_out)
        elif norm.startswith("DLS"):
            dls_search(graph, origin, destination, depth_limit=depth_limit, trace_out=trace_out)
        elif norm == "IDS":
            ids_search(graph, origin, destination, trace_out=trace_out)
        elif norm == "Bidirectional BFS":
            bidirectional_search(graph, origin, destination, trace_out=trace_out)
        elif norm == "Greedy Best-First":
            greedy_best_first_search(graph, origin, destination, trace_out=trace_out)
        elif norm == "RBFS":
            rbfs_search(graph, origin, destination, trace_out=trace_out)
    except (SmartCampusError, ValueError):
        return trace_out
    return trace_out
