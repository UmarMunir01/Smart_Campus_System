"""Demo and comparison search algorithms specified in the master architecture diagram.

Implements the exploratory comparison algorithms (DFS, DLS, IDS, Bidirectional BFS,
Greedy Best-First, and RBFS) cleanly separated from operational routing (BFS, UCS, A*).
"""

import heapq
import math
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from src.common.exceptions import NoRouteError
from src.common.models import RouteResult
from src.search.bfs import _compute_path_weight
from src.search.graph import CampusGraph
from src.search.trace import SearchTraceRecorder


def _build_comparison_result(
    graph: CampusGraph,
    algorithm_used: str,
    algorithm_reason: str,
    path: List[str],
    expanded_nodes: List[str],
    explanation: str,
) -> RouteResult:
    """Construct a standardized RouteResult for comparison search algorithms.

    Args:
        graph: Loaded CampusGraph instance.
        algorithm_used: Algorithm label (e.g. 'DFS', 'IDS', 'RBFS').
        algorithm_reason: Policy note clarifying comparison-only execution.
        path: Sequence of node names from origin to destination.
        expanded_nodes: Unique ordered list of expanded node names.
        explanation: Human-readable search summary.

    Returns:
        Populated RouteResult dataclass instance.
    """
    edge_count = max(0, len(path) - 1)
    total_cost = _compute_path_weight(graph, path) if edge_count > 0 else 0.0
    return RouteResult(
        algorithm_used=algorithm_used,
        algorithm_reason=algorithm_reason,
        path=path,
        edge_count=edge_count,
        total_cost=total_cost,
        expanded_nodes=expanded_nodes,
        expanded_count=len(expanded_nodes),
        explanation=explanation,
    )


def _record_expanded(expanded_nodes: List[str], seen_expanded: Set[str], node: str) -> None:
    """Append node to expanded_nodes only on its first expansion.

    Args:
        expanded_nodes: Ordered expansion history list.
        seen_expanded: Set of previously recorded node names.
        node: Node name currently being expanded.

    Returns:
        None.
    """
    if node not in seen_expanded:
        seen_expanded.add(node)
        expanded_nodes.append(node)


def dfs_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find a path from origin to destination using Depth-First Search (DFS).

    Args:
        graph: Loaded CampusGraph instance.
        origin: Starting campus node name.
        destination: Target campus node name.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult for the discovered path (not guaranteed optimal in hops or cost).

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination is unreachable from origin.
    """
    graph.validate_endpoints(origin, destination)
    reason = "Demo / comparison algorithm: Depth-First Search (DFS)."
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "DFS")
        if trace_out is not None
        else None
    )

    if origin == destination:
        if recorder is not None:
            recorder.record_trivial_route(
                origin, f"DFS trivial route at '{origin}'; 0 edges, cost 0.0."
            )
            trace_out.extend(recorder.steps)
        return _build_comparison_result(
            graph,
            "DFS",
            reason,
            [origin],
            [origin],
            f"DFS trivial route at '{origin}'; 0 edges, cost 0.0.",
        )

    stack: List[Tuple[str, List[str]]] = [(origin, [origin])]
    visited: Set[str] = set()
    expanded_nodes: List[str] = []

    if recorder is not None:
        recorder.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Initialized DFS stack with {origin} (depth 0).",
        )

    while stack:
        current, path = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        expanded_nodes.append(current)
        cur_depth = len(path) - 1
        cur_cost = _compute_path_weight(graph, path)

        if recorder is not None:
            recorder.set_node_metrics(
                current,
                g=cur_cost,
                f=float(cur_depth),
                depth=cur_depth,
                parent=path[-2] if len(path) >= 2 else None,
                mark_visited=True,
            )

        if current == destination:
            if recorder is not None:
                frontier_nodes = [n for n, _ in reversed(stack) if n not in visited]
                recorder.record_step(
                    phase="goal",
                    current_node=current,
                    frontier=frontier_nodes,
                    visited=expanded_nodes,
                    path=path,
                    active_edge=[path[-2], path[-1]] if len(path) >= 2 else None,
                    note=f"DFS reached {destination} at depth {cur_depth} (cost {cur_cost:.1f}).",
                )
                trace_out.extend(recorder.steps)
            return _build_comparison_result(
                graph,
                "DFS",
                reason,
                path,
                expanded_nodes,
                f"DFS reached {destination} in {len(path) - 1} edge(s) (cost {cur_cost:.1f}; "
                f"nodes expanded: {len(expanded_nodes)}).",
            )

        # Push neighbors in reverse alphabetical order so alphabetical first pops first
        pushed: List[str] = []
        for neighbor, _ in reversed(graph.get_neighbors(current)):
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor]))
                pushed.append(neighbor)
                if recorder is not None:
                    nbr_path = path + [neighbor]
                    recorder.set_node_metrics(
                        neighbor,
                        g=_compute_path_weight(graph, nbr_path),
                        f=float(cur_depth + 1),
                        depth=cur_depth + 1,
                        parent=current,
                    )

        if recorder is not None:
            frontier_nodes = [n for n, _ in reversed(stack) if n not in visited]
            recorder.record_step(
                phase="expand",
                current_node=current,
                frontier=frontier_nodes,
                visited=expanded_nodes,
                path=path,
                active_edge=[current, pushed[-1]] if pushed else None,
                note=(
                    f"DFS visited {current} (depth {cur_depth}); "
                    + (
                        f"pushed {', '.join(reversed(pushed))}."
                        if pushed
                        else "dead end, backtracking."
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
            note=f"DFS explored {len(expanded_nodes)} nodes without finding {destination}.",
        )
        trace_out.extend(recorder.steps)

    raise NoRouteError(
        origin,
        destination,
        details=f"DFS explored {len(expanded_nodes)} nodes without finding '{destination}'.",
    )


def _dls_recursive(
    graph: CampusGraph,
    current: str,
    destination: str,
    depth_limit: int,
    path: List[str],
    best_depth_seen: Dict[str, int],
    expanded_nodes: List[str],
    seen_expanded: Set[str],
    recorder: Optional[SearchTraceRecorder] = None,
    prefix_note: str = "",
) -> Tuple[Optional[List[str]], bool]:
    """Recursive helper for Depth-Limited Search tracking depth cutoff.

    Args:
        graph: Loaded CampusGraph instance.
        current: Current node under expansion.
        destination: Target destination node.
        depth_limit: Remaining allowed edge steps from current.
        path: Current candidate path from origin.
        best_depth_seen: Shallowest path depth seen per node to prune worse cycles safely.
        expanded_nodes: Unique ordered expanded node list.
        seen_expanded: Set of nodes already recorded in expanded_nodes.
        recorder: Optional SearchTraceRecorder capturing step snapshots.
        prefix_note: Optional iteration prefix label (used by IDS).

    Returns:
        Tuple of (found_path_or_None, cutoff_occurred).
    """
    _record_expanded(expanded_nodes, seen_expanded, current)
    current_depth = len(path) - 1
    if recorder is not None:
        recorder.set_node_metrics(
            current,
            g=_compute_path_weight(graph, path),
            f=float(current_depth),
            depth=current_depth,
            parent=path[-2] if len(path) >= 2 else None,
            mark_visited=True,
        )

    if current == destination:
        if recorder is not None:
            recorder.record_step(
                phase="goal",
                current_node=current,
                frontier=[],
                visited=expanded_nodes,
                path=list(path),
                active_edge=[path[-2], path[-1]] if len(path) >= 2 else None,
                note=f"{prefix_note}Reached {destination} at depth {current_depth}.",
            )
        return list(path), False

    if depth_limit <= 0:
        if recorder is not None:
            recorder.record_step(
                phase="cutoff",
                current_node=current,
                frontier=[],
                visited=expanded_nodes,
                path=list(path),
                active_edge=[path[-2], path[-1]] if len(path) >= 2 else None,
                note=f"{prefix_note}Depth cutoff reached at {current} (depth {current_depth}).",
            )
        return None, True

    cutoff_occurred = False
    candidate_neighbors: List[str] = []
    for neighbor, _ in graph.get_neighbors(current):
        if neighbor in path:
            continue
        prev_best = best_depth_seen.get(neighbor)
        if prev_best is not None and prev_best <= current_depth + 1:
            continue
        candidate_neighbors.append(neighbor)

    if recorder is not None:
        for nbr in candidate_neighbors:
            recorder.set_node_metrics(
                nbr,
                g=_compute_path_weight(graph, path + [nbr]),
                f=float(current_depth + 1),
                depth=current_depth + 1,
                parent=current,
            )
        recorder.record_step(
            phase="expand",
            current_node=current,
            frontier=candidate_neighbors,
            visited=expanded_nodes,
            path=list(path),
            active_edge=[current, candidate_neighbors[0]] if candidate_neighbors else None,
            note=(
                f"{prefix_note}Expanded {current} (depth {current_depth}); "
                + (
                    f"candidates: {', '.join(candidate_neighbors)}."
                    if candidate_neighbors
                    else "no unpruned neighbors."
                )
            ),
        )

    for neighbor, _ in graph.get_neighbors(current):
        if neighbor in path:
            continue
        prev_best = best_depth_seen.get(neighbor)
        if prev_best is not None and prev_best <= current_depth + 1:
            continue
        best_depth_seen[neighbor] = current_depth + 1

        result_path, child_cutoff = _dls_recursive(
            graph,
            neighbor,
            destination,
            depth_limit - 1,
            path + [neighbor],
            best_depth_seen,
            expanded_nodes,
            seen_expanded,
            recorder=recorder,
            prefix_note=prefix_note,
        )
        if result_path is not None:
            return result_path, False
        if child_cutoff:
            cutoff_occurred = True

    return None, cutoff_occurred


def dls_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    depth_limit: int = 4,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find a path within a fixed edge depth limit using Depth-Limited Search (DLS).

    Args:
        graph: Loaded CampusGraph instance.
        origin: Starting campus node name.
        destination: Target campus node name.
        depth_limit: Maximum edge depth permitted (must be >= 0).
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult if destination is found within depth_limit.

    Raises:
        ValueError: If depth_limit is negative.
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination is unreachable or beyond depth_limit.
    """
    if depth_limit < 0:
        raise ValueError(f"depth_limit must be non-negative, got {depth_limit}.")
    graph.validate_endpoints(origin, destination)
    algo_name = f"DLS(limit={depth_limit})"
    reason = f"Demo / comparison algorithm: Depth-Limited Search with limit={depth_limit}."
    recorder = (
        SearchTraceRecorder(graph, origin, destination, algo_name)
        if trace_out is not None
        else None
    )

    if origin == destination:
        if recorder is not None:
            recorder.record_trivial_route(
                origin, f"DLS trivial route at '{origin}'; 0 edges, cost 0.0."
            )
            trace_out.extend(recorder.steps)
        return _build_comparison_result(
            graph,
            algo_name,
            reason,
            [origin],
            [origin],
            f"DLS trivial route at '{origin}'; 0 edges, cost 0.0.",
        )

    if recorder is not None:
        recorder.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Initialized DLS (limit={depth_limit}) at {origin}.",
        )

    expanded_nodes: List[str] = []
    seen_expanded: Set[str] = set()
    best_depth_seen: Dict[str, int] = {origin: 0}
    path, cutoff = _dls_recursive(
        graph,
        origin,
        destination,
        depth_limit,
        [origin],
        best_depth_seen,
        expanded_nodes,
        seen_expanded,
        recorder=recorder,
    )

    if path is not None:
        if recorder is not None:
            trace_out.extend(recorder.steps)
        total_cost = _compute_path_weight(graph, path)
        return _build_comparison_result(
            graph,
            algo_name,
            reason,
            path,
            expanded_nodes,
            f"DLS (limit={depth_limit}) found {destination} in {len(path) - 1} edge(s) "
            f"(cost {total_cost:.1f}; nodes expanded: {len(expanded_nodes)}).",
        )

    status_note = (
        f"cutoff at depth {depth_limit}"
        if cutoff
        else f"exhausted reachable nodes within depth {depth_limit}"
    )
    if recorder is not None:
        recorder.record_step(
            phase="failed",
            current_node=None,
            frontier=[],
            visited=expanded_nodes,
            path=[],
            note=f"DLS ({status_note}) did not find {destination}.",
        )
        trace_out.extend(recorder.steps)
    raise NoRouteError(
        origin,
        destination,
        details=f"DLS ({status_note}) expanded {len(expanded_nodes)} nodes without finding '{destination}'.",
    )


def ids_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    max_depth: Optional[int] = None,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find a fewest-hop path using Iterative Deepening Search (IDS).

    Args:
        graph: Loaded CampusGraph instance.
        origin: Starting campus node name.
        destination: Target campus node name.
        max_depth: Optional upper bound on depth iterations (defaults to len(nodes) - 1).
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult guaranteed to match the minimum edge hop count.

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination cannot be reached within max_depth.
    """
    graph.validate_endpoints(origin, destination)
    reason = "Demo / comparison algorithm: Iterative Deepening Search (IDS)."
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "IDS")
        if trace_out is not None
        else None
    )

    if origin == destination:
        if recorder is not None:
            recorder.record_trivial_route(
                origin, f"IDS trivial route at '{origin}'; 0 edges, cost 0.0."
            )
            trace_out.extend(recorder.steps)
        return _build_comparison_result(
            graph,
            "IDS",
            reason,
            [origin],
            [origin],
            f"IDS trivial route at '{origin}'; 0 edges, cost 0.0.",
        )

    limit_cap = max_depth if max_depth is not None else max(0, len(graph.nodes) - 1)
    expanded_nodes: List[str] = []
    seen_expanded: Set[str] = set()
    total_iterations = 0

    for limit in range(limit_cap + 1):
        total_iterations += 1
        iter_expanded: List[str] = []
        iter_seen: Set[str] = set()
        best_depth_seen: Dict[str, int] = {origin: 0}
        if recorder is not None:
            recorder.reset_tracking()
            recorder.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
            recorder.record_step(
                phase="init",
                current_node=None,
                frontier=[origin],
                visited=[],
                path=[origin],
                note=f"[IDS depth={limit}] Starting iteration from {origin}.",
            )
        path, cutoff = _dls_recursive(
            graph,
            origin,
            destination,
            limit,
            [origin],
            best_depth_seen,
            iter_expanded,
            iter_seen,
            recorder=recorder,
            prefix_note=f"[IDS depth={limit}] ",
        )
        for node in iter_expanded:
            _record_expanded(expanded_nodes, seen_expanded, node)

        if path is not None:
            if recorder is not None:
                trace_out.extend(recorder.steps)
            total_cost = _compute_path_weight(graph, path)
            return _build_comparison_result(
                graph,
                "IDS",
                reason,
                path,
                expanded_nodes,
                f"IDS found fewest-stops route in {len(path) - 1} edge(s) at depth limit {limit} "
                f"(cost {total_cost:.1f}; {total_iterations} iterations, unique nodes expanded: {len(expanded_nodes)}).",
            )
        if not cutoff:
            break

    if recorder is not None:
        recorder.record_step(
            phase="failed",
            current_node=None,
            frontier=[],
            visited=expanded_nodes,
            path=[],
            note=f"IDS explored up to depth {limit_cap} without finding {destination}.",
        )
        trace_out.extend(recorder.steps)

    raise NoRouteError(
        origin,
        destination,
        details=f"IDS explored up to depth {limit_cap} without finding '{destination}'.",
    )


def bidirectional_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find a fewest-hop path by expanding BFS frontiers simultaneously from origin and destination.

    Args:
        graph: Loaded CampusGraph instance.
        origin: Starting campus node name.
        destination: Target campus node name.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult matching minimum edge hop count.

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If the forward and backward frontiers never meet.
    """
    graph.validate_endpoints(origin, destination)
    reason = "Demo / comparison algorithm: Bidirectional Breadth-First Search."
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "Bidirectional BFS")
        if trace_out is not None
        else None
    )

    if origin == destination:
        if recorder is not None:
            recorder.record_trivial_route(
                origin, f"Bidirectional BFS trivial route at '{origin}'; 0 edges, cost 0.0."
            )
            trace_out.extend(recorder.steps)
        return _build_comparison_result(
            graph,
            "Bidirectional BFS",
            reason,
            [origin],
            [origin],
            f"Bidirectional BFS trivial route at '{origin}'; 0 edges, cost 0.0.",
        )

    fwd_queue: deque = deque([origin])
    bwd_queue: deque = deque([destination])
    fwd_parent: Dict[str, Optional[str]] = {origin: None}
    bwd_parent: Dict[str, Optional[str]] = {destination: None}
    fwd_depth: Dict[str, int] = {origin: 0}
    bwd_depth: Dict[str, int] = {destination: 0}
    expanded_nodes: List[str] = []
    seen_expanded: Set[str] = set()

    if recorder is not None:
        recorder.set_node_metrics(origin, g=0.0, f=0.0, depth=0, parent=None)
        recorder.set_node_metrics(destination, g=0.0, f=0.0, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin, destination],
            visited=[],
            path=[origin],
            note=f"Initialized dual BFS frontiers at {origin} and {destination}.",
        )

    def _assemble_path(meet_node: str) -> List[str]:
        """Join forward prefix and backward suffix around the meeting vertex."""
        left: List[str] = []
        cursor: Optional[str] = meet_node
        while cursor is not None:
            left.append(cursor)
            cursor = fwd_parent[cursor]
        left.reverse()

        right: List[str] = []
        cursor = bwd_parent[meet_node]
        while cursor is not None:
            right.append(cursor)
            cursor = bwd_parent[cursor]
        return left + right

    while fwd_queue and bwd_queue:
        # Expand one full level from the smaller frontier to preserve hop optimality
        expand_forward = len(fwd_queue) <= len(bwd_queue)
        if expand_forward:
            level_size = len(fwd_queue)
            for _ in range(level_size):
                current = fwd_queue.popleft()
                _record_expanded(expanded_nodes, seen_expanded, current)
                d_cur = fwd_depth[current]
                if recorder is not None:
                    recorder.set_node_metrics(
                        current,
                        g=float(d_cur),
                        f=float(d_cur),
                        depth=d_cur,
                        parent=fwd_parent[current],
                        mark_visited=True,
                    )
                for neighbor, _ in graph.get_neighbors(current):
                    if neighbor not in fwd_parent:
                        fwd_parent[neighbor] = current
                        fwd_depth[neighbor] = d_cur + 1
                        fwd_queue.append(neighbor)
                        if recorder is not None:
                            recorder.set_node_metrics(
                                neighbor,
                                g=float(d_cur + 1),
                                f=float(d_cur + 1),
                                depth=d_cur + 1,
                                parent=current,
                            )
                    if neighbor in bwd_parent:
                        path = _assemble_path(neighbor)
                        total_cost = _compute_path_weight(graph, path)
                        if recorder is not None:
                            recorder.set_node_metrics(neighbor, mark_visited=True)
                            recorder.record_step(
                                phase="goal",
                                current_node=neighbor,
                                frontier=list(fwd_queue) + list(bwd_queue),
                                visited=expanded_nodes,
                                path=path,
                                active_edge=[current, neighbor],
                                note=f"Frontiers met at {neighbor} ({len(path) - 1} edges, cost {total_cost:.1f}).",
                            )
                            trace_out.extend(recorder.steps)
                        return _build_comparison_result(
                            graph,
                            "Bidirectional BFS",
                            reason,
                            path,
                            expanded_nodes,
                            f"Bidirectional BFS met at '{neighbor}' yielding {len(path) - 1} edge(s) "
                            f"(cost {total_cost:.1f}; nodes expanded: {len(expanded_nodes)}).",
                        )
                if recorder is not None:
                    recorder.record_step(
                        phase="expand",
                        current_node=current,
                        frontier=list(fwd_queue) + list(bwd_queue),
                        visited=expanded_nodes,
                        path=[],
                        note=f"Forward wave expanded {current} (depth {d_cur}).",
                    )
        else:
            level_size = len(bwd_queue)
            for _ in range(level_size):
                current = bwd_queue.popleft()
                _record_expanded(expanded_nodes, seen_expanded, current)
                d_cur = bwd_depth[current]
                if recorder is not None:
                    recorder.set_node_metrics(
                        current,
                        g=float(d_cur),
                        f=float(d_cur),
                        depth=d_cur,
                        parent=bwd_parent[current],
                        mark_visited=True,
                    )
                for neighbor, _ in graph.get_neighbors(current):
                    if neighbor not in bwd_parent:
                        bwd_parent[neighbor] = current
                        bwd_depth[neighbor] = d_cur + 1
                        bwd_queue.append(neighbor)
                        if recorder is not None:
                            recorder.set_node_metrics(
                                neighbor,
                                g=float(d_cur + 1),
                                f=float(d_cur + 1),
                                depth=d_cur + 1,
                                parent=current,
                            )
                    if neighbor in fwd_parent:
                        path = _assemble_path(neighbor)
                        total_cost = _compute_path_weight(graph, path)
                        if recorder is not None:
                            recorder.set_node_metrics(neighbor, mark_visited=True)
                            recorder.record_step(
                                phase="goal",
                                current_node=neighbor,
                                frontier=list(fwd_queue) + list(bwd_queue),
                                visited=expanded_nodes,
                                path=path,
                                active_edge=[neighbor, current],
                                note=f"Frontiers met at {neighbor} ({len(path) - 1} edges, cost {total_cost:.1f}).",
                            )
                            trace_out.extend(recorder.steps)
                        return _build_comparison_result(
                            graph,
                            "Bidirectional BFS",
                            reason,
                            path,
                            expanded_nodes,
                            f"Bidirectional BFS met at '{neighbor}' yielding {len(path) - 1} edge(s) "
                            f"(cost {total_cost:.1f}; nodes expanded: {len(expanded_nodes)}).",
                        )
                if recorder is not None:
                    recorder.record_step(
                        phase="expand",
                        current_node=current,
                        frontier=list(fwd_queue) + list(bwd_queue),
                        visited=expanded_nodes,
                        path=[],
                        note=f"Backward wave expanded {current} (depth {d_cur}).",
                    )

    if recorder is not None:
        recorder.record_step(
            phase="failed",
            current_node=None,
            frontier=[],
            visited=expanded_nodes,
            path=[],
            note=f"Bidirectional BFS explored {len(expanded_nodes)} nodes without meeting.",
        )
        trace_out.extend(recorder.steps)

    raise NoRouteError(
        origin,
        destination,
        details=f"Bidirectional BFS explored {len(expanded_nodes)} nodes without meeting.",
    )


def greedy_best_first_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find a route prioritizing lowest heuristic estimate h(n) (Greedy Best-First Search).

    Args:
        graph: Loaded CampusGraph instance with node coordinates.
        origin: Starting campus node name.
        destination: Target campus node name.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult for the heuristically guided path (fast, not guaranteed cost-optimal).

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination is unreachable.
    """
    graph.validate_endpoints(origin, destination)
    reason = "Demo / comparison algorithm: Greedy Best-First Search using h(n) only."
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "Greedy Best-First")
        if trace_out is not None
        else None
    )

    if origin == destination:
        if recorder is not None:
            recorder.record_trivial_route(
                origin, f"Greedy Best-First trivial route at '{origin}'; 0 edges, cost 0.0."
            )
            trace_out.extend(recorder.steps)
        return _build_comparison_result(
            graph,
            "Greedy Best-First",
            reason,
            [origin],
            [origin],
            f"Greedy Best-First trivial route at '{origin}'; 0 edges, cost 0.0.",
        )

    h_start = graph.heuristic(origin, destination)
    pq: List[Tuple[float, str, List[str]]] = [
        (round(h_start, 12), origin, [origin])
    ]
    visited: Set[str] = {origin}
    expanded_nodes: List[str] = []

    if recorder is not None:
        recorder.set_node_metrics(origin, g=0.0, f=h_start, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Initialized Greedy queue with {origin} (h={h_start:.2f}).",
        )

    while pq:
        h_cur, current, path = heapq.heappop(pq)
        expanded_nodes.append(current)
        cur_cost = _compute_path_weight(graph, path)

        if recorder is not None:
            recorder.set_node_metrics(
                current,
                g=cur_cost,
                f=h_cur,
                depth=len(path) - 1,
                parent=path[-2] if len(path) >= 2 else None,
                mark_visited=True,
            )

        if current == destination:
            if recorder is not None:
                frontier_nodes = [item[1] for item in pq]
                recorder.record_step(
                    phase="goal",
                    current_node=current,
                    frontier=frontier_nodes,
                    visited=expanded_nodes,
                    path=path,
                    active_edge=[path[-2], path[-1]] if len(path) >= 2 else None,
                    note=f"Greedy Best-First reached {destination} (cost {cur_cost:.1f}).",
                )
                trace_out.extend(recorder.steps)
            return _build_comparison_result(
                graph,
                "Greedy Best-First",
                reason,
                path,
                expanded_nodes,
                f"Greedy Best-First found route to {destination} in {len(path) - 1} edge(s) "
                f"(cost {cur_cost:.1f}; nodes expanded: {len(expanded_nodes)}).",
            )

        added: List[str] = []
        for neighbor, _ in graph.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                h_val = round(graph.heuristic(neighbor, destination), 12)
                nbr_path = path + [neighbor]
                heapq.heappush(pq, (h_val, neighbor, nbr_path))
                added.append(neighbor)
                if recorder is not None:
                    recorder.set_node_metrics(
                        neighbor,
                        g=_compute_path_weight(graph, nbr_path),
                        f=h_val,
                        depth=len(path),
                        parent=current,
                    )

        if recorder is not None:
            frontier_nodes = [item[1] for item in pq]
            recorder.record_step(
                phase="expand",
                current_node=current,
                frontier=frontier_nodes,
                visited=expanded_nodes,
                path=path,
                active_edge=[current, added[-1]] if added else None,
                note=(
                    f"Expanded {current} (h={h_cur:.2f}); "
                    + (f"queued {', '.join(added)}." if added else "no new neighbors.")
                ),
            )

    if recorder is not None:
        recorder.record_step(
            phase="failed",
            current_node=None,
            frontier=[],
            visited=expanded_nodes,
            path=[],
            note=f"Greedy Best-First failed to reach {destination}.",
        )
        trace_out.extend(recorder.steps)

    raise NoRouteError(
        origin,
        destination,
        details=f"Greedy Best-First explored {len(expanded_nodes)} nodes without reaching '{destination}'.",
    )


def rbfs_search(
    graph: CampusGraph,
    origin: str,
    destination: str,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> RouteResult:
    """Find an optimal weighted path using Recursive Best-First Search (RBFS).

    Args:
        graph: Loaded CampusGraph instance with admissible & consistent heuristic.
        origin: Starting campus node name.
        destination: Target campus node name.
        trace_out: Optional list populated with per-step traversal snapshots.

    Returns:
        RouteResult matching optimal weighted cost when heuristic is admissible.

    Raises:
        UnknownLocationError: If origin or destination is not in the graph.
        NoRouteError: If destination is unreachable from origin.
    """
    graph.validate_endpoints(origin, destination)
    reason = "Demo / comparison algorithm: Recursive Best-First Search (RBFS)."
    recorder = (
        SearchTraceRecorder(graph, origin, destination, "RBFS")
        if trace_out is not None
        else None
    )

    if origin == destination:
        if recorder is not None:
            recorder.record_trivial_route(
                origin, f"RBFS trivial route at '{origin}'; 0 edges, cost 0.0."
            )
            trace_out.extend(recorder.steps)
        return _build_comparison_result(
            graph,
            "RBFS",
            reason,
            [origin],
            [origin],
            f"RBFS trivial route at '{origin}'; 0 edges, cost 0.0.",
        )

    expanded_nodes: List[str] = []
    seen_expanded: Set[str] = set()
    total_expansions = 0

    if recorder is not None:
        h_init = graph.heuristic(origin, destination)
        recorder.set_node_metrics(origin, g=0.0, f=h_init, depth=0, parent=None)
        recorder.record_step(
            phase="init",
            current_node=None,
            frontier=[origin],
            visited=[],
            path=[origin],
            note=f"Initialized RBFS at {origin} (f={h_init:.2f}, limit=inf).",
        )

    def _rbfs(
        node: str,
        g_cost: float,
        f_val: float,
        f_limit: float,
        path: List[str],
        path_set: Set[str],
    ) -> Tuple[Optional[List[str]], float]:
        """Recursive RBFS worker returning (best_path_or_None, backed_up_f_value)."""
        nonlocal total_expansions
        _record_expanded(expanded_nodes, seen_expanded, node)
        total_expansions += 1

        if recorder is not None:
            recorder.set_node_metrics(
                node,
                g=g_cost,
                f=f_val,
                depth=len(path) - 1,
                parent=path[-2] if len(path) >= 2 else None,
                mark_visited=True,
            )

        if node == destination:
            if recorder is not None:
                recorder.record_step(
                    phase="goal",
                    current_node=node,
                    frontier=[],
                    visited=expanded_nodes,
                    path=list(path),
                    active_edge=[path[-2], path[-1]] if len(path) >= 2 else None,
                    note=f"RBFS reached {destination} with optimal cost g={g_cost:.1f}, f={f_val:.2f}.",
                )
            return list(path), f_val

        successors: List[List[object]] = []
        for neighbor, weight in graph.get_neighbors(node):
            if neighbor in path_set:
                continue
            child_g = g_cost + weight
            child_h = graph.heuristic(neighbor, destination)
            child_f = max(child_g + child_h, f_val)
            # Store [f_score, node_name, g_cost] so min selection tie-breaks alphabetically
            successors.append([round(child_f, 12), neighbor, child_g])
            if recorder is not None:
                recorder.set_node_metrics(
                    neighbor,
                    g=child_g,
                    f=child_f,
                    depth=len(path),
                    parent=node,
                )

        if not successors:
            return None, math.inf

        if recorder is not None:
            recorder.record_step(
                phase="expand",
                current_node=node,
                frontier=[str(s[1]) for s in successors],
                visited=expanded_nodes,
                path=list(path),
                active_edge=[node, str(successors[0][1])],
                note=f"RBFS expanded {node} (f={f_val:.2f}, limit={'inf' if math.isinf(f_limit) else f'{f_limit:.2f}'}).",
            )

        while True:
            successors.sort(key=lambda item: (item[0], item[1]))
            best = successors[0]
            if float(best[0]) > f_limit:
                return None, float(best[0])

            alternative = float(successors[1][0]) if len(successors) > 1 else math.inf
            best_node = str(best[1])
            best_g = float(best[2])
            path.append(best_node)
            path_set.add(best_node)
            result_path, backed_up_f = _rbfs(
                best_node,
                best_g,
                float(best[0]),
                min(f_limit, alternative),
                path,
                path_set,
            )
            path.pop()
            path_set.remove(best_node)
            best[0] = backed_up_f
            if result_path is not None:
                return result_path, backed_up_f

    start_f = round(graph.heuristic(origin, destination), 12)
    final_path, _ = _rbfs(origin, 0.0, start_f, math.inf, [origin], {origin})

    if final_path is None:
        if recorder is not None:
            recorder.record_step(
                phase="failed",
                current_node=None,
                frontier=[],
                visited=expanded_nodes,
                path=[],
                note=f"RBFS failed to reach {destination}.",
            )
            trace_out.extend(recorder.steps)
        raise NoRouteError(
            origin,
            destination,
            details=f"RBFS explored {len(expanded_nodes)} unique nodes without reaching '{destination}'.",
        )

    if recorder is not None:
        trace_out.extend(recorder.steps)

    total_cost = _compute_path_weight(graph, final_path)
    return _build_comparison_result(
        graph,
        "RBFS",
        reason,
        final_path,
        expanded_nodes,
        f"RBFS found optimal weighted route from {origin} to {destination} with cost {total_cost:.1f} "
        f"({len(final_path) - 1} edge(s); unique nodes expanded: {len(expanded_nodes)}, "
        f"total expansions: {total_expansions}).",
    )
