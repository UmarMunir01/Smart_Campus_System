"""Uniform Cost Search (UCS) for optimal weighted campus routing.

Uses a min-heap priority queue ordered by cumulative path cost g(n),
with alphabetical node-name tie-breaking and neighbor expansion order.
"""

import heapq
from typing import Any, Dict, List, Optional, Set, Tuple

from src.common.exceptions import NoRouteError
from src.common.models import RouteResult
from src.search.graph import CampusGraph
from src.search.trace import SearchTraceRecorder


def ucs_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    algorithm_reason: str = "Weighted shortest-distance search using Uniform Cost Search (UCS).",
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find the minimum-cost weighted path from origin to destination using UCS.

    Args:
        graph: Loaded CampusGraph instance.
        origin: Starting campus node name.
        destination: Target campus node name.
        algorithm_reason: Explanation for selecting UCS.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult containing optimal weighted path, cost, edge count, and expanded nodes.

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination is unreachable from origin.
    """
    graph.validate_endpoints(origin, destination)
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "UCS")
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
                note=f"Start at {origin} (g=0.0).",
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
            algorithm_used="UCS",
            algorithm_reason=algorithm_reason,
            path=[origin],
            edge_count=0,
            total_cost=0.0,
            expanded_nodes=[origin],
            expanded_count=1,
            explanation=f"Origin and destination are identical ('{origin}'); total cost is 0.0.",
        )

    # Heap items: (cumulative_cost, node_name, path_list)
    # Tie-breaking is deterministic via alphabetical comparison of node_name.
    pq: List[Tuple[float, str, List[str]]] = [(0.0, origin, [origin])]
    best_cost: Dict[str, float] = {origin: 0.0}
    expanded_set: Set[str] = set()
    expanded_nodes: List[str] = []

    if recorder is not None:
        recorder.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Initialized UCS priority queue with {origin} (g=0.0).",
        )

    while pq:
        g_cost, current, path = heapq.heappop(pq)

        if current in expanded_set:
            continue

        expanded_set.add(current)
        expanded_nodes.append(current)
        if recorder is not None:
            recorder.set_node_metrics(
                current,
                g=g_cost,
                f=g_cost,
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
                    note=f"UCS reached {destination} with optimal cost g={g_cost:.1f}.",
                )
                trace_out.extend(recorder.steps)
            return RouteResult(
                algorithm_used="UCS",
                algorithm_reason=algorithm_reason,
                path=path,
                edge_count=edge_count,
                total_cost=g_cost,
                expanded_nodes=expanded_nodes,
                expanded_count=len(expanded_nodes),
                explanation=(
                    f"UCS found minimum-cost route from {origin} to {destination} "
                    f"with total cost {g_cost:.1f} across {edge_count} edge(s) "
                    f"(nodes expanded: {len(expanded_nodes)})."
                ),
            )

        relaxed: List[str] = []
        for neighbor, weight in graph.get_neighbors(current):
            if neighbor in expanded_set:
                continue
            new_cost = g_cost + weight
            if neighbor not in best_cost or new_cost < best_cost[neighbor]:
                best_cost[neighbor] = new_cost
                heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))
                relaxed.append(neighbor)
                if recorder is not None:
                    recorder.set_node_metrics(
                        neighbor,
                        g=new_cost,
                        f=new_cost,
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
                    f"Expanded {current} (g={g_cost:.1f}); "
                    + (
                        f"updated frontier {', '.join(relaxed)}."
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
            note=f"UCS exhausted reachable nodes without reaching {destination}.",
        )
        trace_out.extend(recorder.steps)

    raise NoRouteError(
        origin,
        destination,
        details=f"UCS explored {len(expanded_nodes)} reachable nodes without reaching '{destination}'.",
    )
