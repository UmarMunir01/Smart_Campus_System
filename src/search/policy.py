"""Search policy selector choosing BFS, A*, or UCS fallback.

Implements Non-Negotiable Rule 5:
- BFS for unweighted / fewest_stops problems.
- A* for weighted / shortest_distance problems when heuristic is validated.
- UCS as deterministic fallback when heuristic is unavailable or fails validation.
"""

from typing import Any, Dict, List, Optional

from src.common.enums import RouteMode
from src.common.models import RouteResult
from src.search.astar import astar_search
from src.search.bfs import bfs_search
from src.search.graph import CampusGraph
from src.search.ucs import ucs_search


def find_route(
    origin: str,
    destination: str,
    route_mode: RouteMode = RouteMode.SHORTEST_DISTANCE,
    graph: Optional[CampusGraph] = None,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Select and execute the appropriate graph search algorithm per project policy.

    Args:
        origin: Starting campus node name.
        destination: Target campus node name.
        route_mode: RouteMode.FEWEST_STOPS or RouteMode.SHORTEST_DISTANCE.
        graph: Optional pre-loaded CampusGraph instance.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult dataclass detailing algorithm chosen, path, cost, and expanded nodes.

    Raises:
        UnknownLocationError: If origin or destination is unknown.
        NoRouteError: If destination is unreachable.
    """
    if graph is None:
        graph = CampusGraph()

    if route_mode == RouteMode.FEWEST_STOPS:
        reason = "Policy: route_mode is 'fewest_stops' (unweighted hop count) -> BFS selected."
        return bfs_search(graph, origin, destination, algorithm_reason=reason, trace_out=trace_out)

    # Shortest distance (weighted) policy
    suitable, heuristic_msg = graph.is_heuristic_suitable()
    if suitable:
        reason = (
            f"Policy: route_mode is 'shortest_distance' and heuristic passed validation "
            f"({heuristic_msg}) -> A* selected."
        )
        return astar_search(graph, origin, destination, algorithm_reason=reason, trace_out=trace_out)
    else:
        reason = (
            f"Policy: route_mode is 'shortest_distance', but heuristic is unsuitable "
            f"({heuristic_msg}) -> UCS fallback selected."
        )
        return ucs_search(graph, origin, destination, algorithm_reason=reason, trace_out=trace_out)
