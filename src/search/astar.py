"""A* Search using validated scaled straight-line distance heuristic.

Uses a min-heap ordered by f(n) = g(n) + h(n), with alphabetical node-name
tie-breaking and neighbor expansion order.
"""

import heapq
from typing import Any, Dict, List, Optional, Set, Tuple

from src.common.exceptions import NoRouteError
from src.common.models import RouteResult
from src.search.graph import CampusGraph
from src.search.trace import SearchTraceRecorder


def astar_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    algorithm_reason: str = "Weighted shortest-distance routing requested with validated admissible & consistent heuristic -> A* selected.",
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find the minimum-cost weighted path from origin to destination using A* Search.

    Args:
        graph: Loaded CampusGraph instance with validated heuristic scale K.
        origin: Starting campus node name.
        destination: Target campus node name.
        algorithm_reason: Explanation for selecting A*.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult containing optimal weighted path, cost, edge count, and expanded nodes.

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination is unreachable from origin.
    """
    graph.validate_endpoints(origin, destination)
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "A*")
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
                note=f"Start at {origin} (f=0.0).",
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
            algorithm_used="A*",
            algorithm_reason=algorithm_reason,
            path=[origin],
            edge_count=0,
            total_cost=0.0,
            expanded_nodes=[origin],
            expanded_count=1,
            explanation=f"Origin and destination are identical ('{origin}'); total cost is 0.0.",
        )

    h_start = graph.heuristic(origin, destination)
    # Heap items: (f_cost, node_name, g_cost, path_list)
    # Tie-breaking is deterministic via alphabetical node_name comparison.
    pq: List[Tuple[float, str, float, List[str]]] = [
        (round(h_start, 12), origin, 0.0, [origin])
    ]
    best_g: Dict[str, float] = {origin: 0.0}
    expanded_set: Set[str] = set()
    expanded_nodes: List[str] = []

    if recorder is not None:
        recorder.set_node_metrics(origin, g=0.0, f=h_start, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Initialized A* open set with {origin} (g=0.0, h={h_start:.2f}, f={h_start:.2f}).",
        )

    while pq:
        f_cost, current, g_cost, path = heapq.heappop(pq)

        if current in expanded_set:
            continue

        expanded_set.add(current)
        expanded_nodes.append(current)
        if recorder is not None:
            recorder.set_node_metrics(
                current,
                g=g_cost,
                f=f_cost,
                depth=len(path) - 1,
                parent=path[-2] if len(path) >= 2 else None,
                mark_visited=True,
            )

        if current == destination:
            edge_count = len(path) - 1
            if recorder is not None:
                frontier_nodes = [item[1] for item in pq if item[1] not in expanded_set]
                recorder.record_step(
                    phase="goal",
                    current_node=current,
                    frontier=frontier_nodes,
                    visited=expanded_nodes,
                    path=path,
                    active_edge=[path[-2], path[-1]] if len(path) >= 2 else None,
                    note=f"A* reached {destination} with optimal cost g={g_cost:.1f}, f={f_cost:.2f}.",
                )
                trace_out.extend(recorder.steps)
            return RouteResult(
                algorithm_used="A*",
                algorithm_reason=algorithm_reason,
                path=path,
                edge_count=edge_count,
                total_cost=g_cost,
                expanded_nodes=expanded_nodes,
                expanded_count=len(expanded_nodes),
                explanation=(
                    f"A* found optimal weighted route from {origin} to {destination} "
                    f"with total cost {g_cost:.1f} across {edge_count} edge(s) "
                    f"(K={graph.k_scale:.4f}, nodes expanded: {len(expanded_nodes)})."
                ),
            )

        relaxed: List[str] = []
        for neighbor, weight in graph.get_neighbors(current):
            if neighbor in expanded_set:
                continue
            new_g = g_cost + weight
            if neighbor not in best_g or new_g < best_g[neighbor]:
                best_g[neighbor] = new_g
                h_nbr = graph.heuristic(neighbor, destination)
                new_f = round(new_g + h_nbr, 12)
                heapq.heappush(pq, (new_f, neighbor, new_g, path + [neighbor]))
                relaxed.append(neighbor)
                if recorder is not None:
                    recorder.set_node_metrics(
                        neighbor,
                        g=new_g,
                        f=new_g + h_nbr,
                        depth=len(path),
                        parent=current,
                    )

        if recorder is not None:
            frontier_nodes = [item[1] for item in pq if item[1] not in expanded_set]
            recorder.record_step(
                phase="expand",
                current_node=current,
                frontier=frontier_nodes,
                visited=expanded_nodes,
                path=path,
                active_edge=[current, relaxed[-1]] if relaxed else None,
                note=(
                    f"Expanded {current} (g={g_cost:.1f}, f={f_cost:.2f}); "
                    + (
                        f"updated {', '.join(relaxed)}."
                        if relaxed
                        else "no improvements."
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
            note=f"A* exhausted reachable nodes without reaching {destination}.",
        )
        trace_out.extend(recorder.steps)

    raise NoRouteError(
        origin,
        destination,
        details=f"A* explored {len(expanded_nodes)} reachable nodes without reaching '{destination}'.",
    )
