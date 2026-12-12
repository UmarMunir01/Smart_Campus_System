"""Breadth-First Search (BFS) for unweighted fewest-stops campus routing.

Expands neighbors in strict alphabetical order and tracks exact node expansion order.
"""

from collections import deque
from typing import Any, Dict, List, Optional, Set

from src.common.exceptions import NoRouteError
from src.common.models import RouteResult
from src.search.graph import CampusGraph
from src.search.trace import SearchTraceRecorder


def _compute_path_weight(graph: CampusGraph, path: List[str]) -> float:
    """Calculate total weighted distance along a sequence of connected nodes.

    Args:
        graph: CampusGraph instance.
        path: Ordered list of node names from origin to destination.

    Returns:
        Sum of edge weights along the path.
    """
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        for nbr, w in graph.get_neighbors(u):
            if nbr == v:
                total += w
                break
    return total


def _reconstruct_path(parent: Dict[str, Optional[str]], target: str) -> List[str]:
    """Reconstruct path from origin to target using parent pointers.

    Args:
        parent: Mapping from node name to predecessor node name (or None at origin).
        target: Target node name.

    Returns:
        Ordered list of node names from origin to target.
    """
    path: List[str] = []
    node: Optional[str] = target
    while node is not None:
        path.append(node)
        node = parent.get(node)
    path.reverse()
    return path


def bfs_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    algorithm_reason: str = "Fewest-stops (unweighted) routing requested; BFS selected per Search Policy.",
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find a path with the minimum number of edge hops using Breadth-First Search.

    Args:
        graph: Loaded CampusGraph instance.
        origin: Starting campus node name.
        destination: Target campus node name.
        algorithm_reason: Explanation for why BFS was chosen.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult containing optimal hop path, edge count, weighted cost, and expanded nodes.

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination cannot be reached from origin.
    """
    graph.validate_endpoints(origin, destination)
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "BFS")
        if trace_out is not None
        else None
    )

    if origin == destination:
        if recorder is not None:
            recorder.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
            recorder.record_step(
                phase="init",
                current_node=None,
                frontier=[origin],
                visited=[],
                path=[origin],
                note=f"Start at {origin} (depth 0).",
            )
            recorder.set_node_metrics(origin, mark_visited=True)
            recorder.record_step(
                phase="goal",
                current_node=origin,
                frontier=[],
                visited=[origin],
                path=[origin],
                note=f"Origin and destination are identical ({origin}).",
            )
            trace_out.extend(recorder.steps)
        return RouteResult(
            algorithm_used="BFS",
            algorithm_reason=algorithm_reason,
            path=[origin],
            edge_count=0,
            total_cost=0.0,
            expanded_nodes=[origin],
            expanded_count=1,
            explanation=f"Origin and destination are identical ('{origin}'); 0 stops required.",
        )

    queue: deque = deque([origin])
    visited: Set[str] = {origin}
    parent: Dict[str, Optional[str]] = {origin: None}
    depth_map: Dict[str, int] = {origin: 0}
    expanded_nodes: List[str] = []

    if recorder is not None:
        recorder.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Initialized BFS queue with {origin} (hop depth 0).",
        )

    while queue:
        current = queue.popleft()
        expanded_nodes.append(current)
        if recorder is not None:
            recorder.set_node_metrics(
                current,
                g=float(depth_map[current]),
                f=float(depth_map[current]),
                depth=depth_map[current],
                parent=parent[current],
                mark_visited=True,
            )

        if current == destination:
            path = _reconstruct_path(parent, destination)
            edge_count = len(path) - 1
            total_cost = _compute_path_weight(graph, path)

            if recorder is not None:
                recorder.record_step(
                    phase="goal",
                    current_node=current,
                    frontier=list(queue),
                    visited=expanded_nodes,
                    path=path,
                    active_edge=[path[-2], path[-1]] if len(path) >= 2 else None,
                    note=f"BFS reached {destination} in {edge_count} hop(s) (road cost {total_cost:.1f}).",
                )
                trace_out.extend(recorder.steps)

            return RouteResult(
                algorithm_used="BFS",
                algorithm_reason=algorithm_reason,
                path=path,
                edge_count=edge_count,
                total_cost=total_cost,
                expanded_nodes=expanded_nodes,
                expanded_count=len(expanded_nodes),
                explanation=(
                    f"BFS found fewest-stops route from {origin} to {destination} in {edge_count} edge(s) "
                    f"(weighted road cost along this path: {total_cost:.1f}; "
                    f"nodes expanded: {len(expanded_nodes)})."
                ),
            )

        newly_added: List[str] = []
        for neighbor, _ in graph.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = current
                depth_map[neighbor] = depth_map[current] + 1
                queue.append(neighbor)
                newly_added.append(neighbor)
                if recorder is not None:
                    d_nbr = depth_map[neighbor]
                    recorder.set_node_metrics(
                        neighbor,
                        g=float(d_nbr),
                        f=float(d_nbr),
                        depth=d_nbr,
                        parent=current,
                    )

        if recorder is not None:
            cur_path = _reconstruct_path(parent, current)
            recorder.record_step(
                phase="expand",
                current_node=current,
                frontier=list(queue),
                visited=expanded_nodes,
                path=cur_path,
                active_edge=[current, newly_added[-1]] if newly_added else None,
                note=(
                    f"Expanded {current} (depth {depth_map[current]}); "
                    + (
                        f"enqueued {', '.join(newly_added)}."
                        if newly_added
                        else "no new neighbors."
                    )
                ),
            )

    if recorder is not None:
        recorder.record_step(
            phase="failed",
            current_node=None,
            frontier=[],
            visited=expanded_nodes,
            path=[],
            note=f"BFS exhausted reachable nodes without reaching {destination}.",
        )
        trace_out.extend(recorder.steps)

    raise NoRouteError(
        origin,
        destination,
        details=f"BFS explored {len(expanded_nodes)} reachable nodes without finding '{destination}'.",
    )
