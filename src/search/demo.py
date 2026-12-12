"""Phase 6 Search and Navigation Demonstration Runner.

Demonstrates:
1. Loaded campus graph statistics, alphabetical neighbor ordering rule, and computed heuristic scale K.
2. Main_Gate to AI_Lab comparison across BFS, UCS, and A*.
3. Hostel to AI_Lab demonstration proving 'fewest stops is not always cheapest' (BFS cost 7 vs UCS/A* cost 6).
4. Policy fallback to UCS when coordinates are missing or heuristic validation fails.
5. Error & edge-case handling (identical origin/destination, unknown node, unreachable node).
Saves complete transcript to docs/outputs/search_demo.txt.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.common.enums import RouteMode
from src.common.exceptions import NoRouteError, SmartCampusError, UnknownLocationError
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
from src.search.graph import CampusGraph
from src.search.policy import find_route
from src.search.ucs import ucs_search


def run_search_demo(output_path: Optional[Path] = None) -> str:
    """Execute all Phase 6 search demonstrations and write transcript to docs/outputs/search_demo.txt.

    Args:
        output_path: Optional destination file path.

    Returns:
        Formatted demonstration report string.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    if output_path is None:
        output_path = project_root / "docs" / "outputs" / "search_demo.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    graph = CampusGraph()
    suitable, suit_msg = graph.is_heuristic_suitable()

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("  SMART CAMPUS AI - SEARCH & NAVIGATION DEMONSTRATIONS (Phase 6)")
    lines.append("=" * 78)
    lines.append(f"Graph Loaded: {len(graph.nodes)} nodes, {len(graph.edges)} undirected edges.")
    lines.append("Neighbor Ordering Rule: Plain Python alphabetical sort on node names (sorted()).")
    lines.append("Priority Queue Tie-Breaking: Alphabetical node name after path cost / f-score.")
    lines.append(
        f"Computed Heuristic Scale K: {graph.k_scale:.6f} (1/3 from Main_Gate-Bus_Stop: weight=1 / dist=3.0)"
    )
    lines.append(
        "Why raw Euclidean distance is inadmissible: Main_Gate(0,4) to Bus_Stop(0,1) has geometric "
        "distance 3.0, which exceeds edge weight 1.0."
    )
    lines.append(f"Heuristic Validation: {suitable} ({suit_msg})")
    lines.append("")

    # --- DEMO 1: Main_Gate to AI_Lab ---
    lines.append("-" * 78)
    lines.append("DEMO 1: Main_Gate -> AI_Lab (BFS vs. UCS vs. A*)")
    lines.append("-" * 78)
    for res in [
        bfs_search(graph, "Main_Gate", "AI_Lab"),
        ucs_search(graph, "Main_Gate", "AI_Lab"),
        astar_search(graph, "Main_Gate", "AI_Lab"),
    ]:
        lines.append(f"[{res.algorithm_used}]")
        lines.append(f"   Path:           {' -> '.join(res.path)}")
        lines.append(f"   Edges / Cost:   {res.edge_count} edges | Weighted Cost = {res.total_cost:.1f}")
        lines.append(f"   Expanded ({res.expanded_count:2d}):  {res.expanded_nodes}")
    lines.append("")

    # --- DEMO 2: Hostel to AI_Lab ---
    lines.append("-" * 78)
    lines.append("DEMO 2: Hostel -> AI_Lab ('Fewest stops is NOT always cheapest')")
    lines.append("-" * 78)
    for res in [
        bfs_search(graph, "Hostel", "AI_Lab"),
        ucs_search(graph, "Hostel", "AI_Lab"),
        astar_search(graph, "Hostel", "AI_Lab"),
    ]:
        lines.append(f"[{res.algorithm_used}]")
        lines.append(f"   Path:           {' -> '.join(res.path)}")
        lines.append(f"   Edges / Cost:   {res.edge_count} edges | Weighted Cost = {res.total_cost:.1f}")
        lines.append(f"   Expanded ({res.expanded_count:2d}):  {res.expanded_nodes}")
    lines.append(
        "   Observation: Under alphabetical neighbor ordering, BFS takes Hostel -> Cafeteria -> Library -> AI_Lab "
        "(3 edges, cost 7.0), while UCS and A* find Hostel -> Cafeteria -> Science_Block -> AI_Lab (cost 6.0)."
    )
    lines.append("")

    # --- DEMO 3: Policy Fallback to UCS ---
    lines.append("-" * 78)
    lines.append("DEMO 3: Search Policy Fallback to UCS (Missing Coordinates)")
    lines.append("-" * 78)
    partial_graph_data = {
        "nodes": {
            "A": {"x": 0, "y": 0},
            "B": {"x": None, "y": None},  # Missing coordinate triggers fallback
            "C": {"x": 4, "y": 0},
        },
        "edges": [
            {"u": "A", "v": "B", "weight": 2},
            {"u": "B", "v": "C", "weight": 3},
            {"u": "A", "v": "C", "weight": 10},
        ],
    }
    partial_graph = CampusGraph(graph_data=partial_graph_data)
    res_fb = find_route("A", "C", route_mode=RouteMode.SHORTEST_DISTANCE, graph=partial_graph)
    lines.append(f"   Selected Algorithm: {res_fb.algorithm_used}")
    lines.append(f"   Policy Reason:      {res_fb.algorithm_reason}")
    lines.append(f"   Path & Cost:        {' -> '.join(res_fb.path)} (Cost: {res_fb.total_cost:.1f})")
    lines.append("")

    # --- DEMO 4: Edge Cases & Safe Error Handling ---
    lines.append("-" * 78)
    lines.append("DEMO 4: Edge Cases & Domain Error Handling")
    lines.append("-" * 78)

    # Trivial route
    res_same = find_route("AI_Lab", "AI_Lab", route_mode=RouteMode.SHORTEST_DISTANCE, graph=graph)
    lines.append(f"1. Same origin & destination ('AI_Lab' -> 'AI_Lab'):")
    lines.append(f"   Path={res_same.path}, Edges={res_same.edge_count}, Cost={res_same.total_cost:.1f}")

    # Unknown location
    try:
        find_route("Main_Gate", "Moon_Base", graph=graph)
    except UnknownLocationError as exc:
        lines.append(f"2. Unknown location test ('Moon_Base'): Caught {type(exc).__name__} -> {exc.message}")

    # Unreachable isolated node
    iso_graph_data = {
        "nodes": {
            "Start": {"x": 0, "y": 0},
            "Connected": {"x": 1, "y": 0},
            "Isolated_Island": {"x": 10, "y": 10},
        },
        "edges": [{"u": "Start", "v": "Connected", "weight": 1}],
    }
    iso_graph = CampusGraph(graph_data=iso_graph_data)
    try:
        find_route("Start", "Isolated_Island", graph=iso_graph)
    except NoRouteError as exc:
        lines.append(f"3. Unreachable node test ('Start' -> 'Isolated_Island'): Caught {type(exc).__name__} -> {exc.message}")

    # --- DEMO 5: Master Diagram Comparison Algorithms (Non-Operational) ---
    lines.append("")
    lines.append("-" * 78)
    lines.append(
        "DEMO 5: Master Diagram Comparison Search (DFS, DLS, IDS, Bidirectional, Greedy, RBFS)"
    )
    lines.append(
        "Note: Operational policy strictly uses BFS (unweighted), A* (weighted), and UCS fallback."
    )
    lines.append("-" * 78)
    for res in [
        dfs_search(graph, "Hostel", "AI_Lab"),
        dls_search(graph, "Hostel", "AI_Lab", depth_limit=4),
        ids_search(graph, "Hostel", "AI_Lab"),
        bidirectional_search(graph, "Hostel", "AI_Lab"),
        greedy_best_first_search(graph, "Hostel", "AI_Lab"),
        rbfs_search(graph, "Hostel", "AI_Lab"),
    ]:
        lines.append(f"[{res.algorithm_used}]")
        lines.append(f"   Path:           {' -> '.join(res.path)}")
        lines.append(f"   Edges / Cost:   {res.edge_count} edges | Weighted Cost = {res.total_cost:.1f}")
        lines.append(f"   Expanded ({res.expanded_count:2d}):  {res.expanded_nodes}")
    try:
        dls_search(graph, "Hostel", "AI_Lab", depth_limit=2)
    except NoRouteError as exc:
        lines.append(f"[DLS(limit=2) Cutoff] Caught {type(exc).__name__} -> {exc.details}")

    lines.append("=" * 78)
    report = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    return report


def compare_search_algorithms(
    graph: CampusGraph,
    origin: str,
    destination: str,
    depth_limit: int = 4,
    include_trace: bool = False,
) -> List[Dict[str, Any]]:
    """Run all 9 operational and Master Diagram search algorithms between two nodes.

    Args:
        graph: Initialized CampusGraph instance.
        origin: Origin landmark node name.
        destination: Destination landmark node name.
        depth_limit: Depth limit for Depth-Limited Search (DLS).
        include_trace: When True, include step-by-step step_log snapshots per algorithm.

    Returns:
        List of result dictionaries containing path, cost, edges, expanded nodes, or error.
    """
    specs = [
        ("BFS", "Operational (Unweighted)", lambda t: bfs_search(graph, origin, destination, trace_out=t)),
        ("A*", "Operational (Weighted)", lambda t: astar_search(graph, origin, destination, trace_out=t)),
        ("UCS", "Operational (Fallback)", lambda t: ucs_search(graph, origin, destination, trace_out=t)),
        ("DFS", "Demo / Comparison", lambda t: dfs_search(graph, origin, destination, trace_out=t)),
        (
            f"DLS(limit={depth_limit})",
            "Demo / Comparison",
            lambda t: dls_search(graph, origin, destination, depth_limit=depth_limit, trace_out=t),
        ),
        ("IDS", "Demo / Comparison", lambda t: ids_search(graph, origin, destination, trace_out=t)),
        (
            "Bidirectional BFS",
            "Demo / Comparison",
            lambda t: bidirectional_search(graph, origin, destination, trace_out=t),
        ),
        (
            "Greedy Best-First",
            "Demo / Comparison",
            lambda t: greedy_best_first_search(graph, origin, destination, trace_out=t),
        ),
        ("RBFS", "Demo / Comparison", lambda t: rbfs_search(graph, origin, destination, trace_out=t)),
    ]

    results: List[Dict[str, Any]] = []
    for label, category, fn in specs:
        trace_log: Optional[List[Dict[str, Any]]] = [] if include_trace else None
        try:
            res = fn(trace_log)
            row: Dict[str, Any] = {
                "algorithm": label,
                "category": category,
                "path": list(res.path),
                "edge_count": res.edge_count,
                "total_cost": res.total_cost,
                "expanded_count": res.expanded_count,
                "expanded_nodes": list(res.expanded_nodes),
                "explanation": res.explanation,
                "error": None,
            }
            if include_trace:
                row["step_log"] = trace_log
            results.append(row)
        except (NoRouteError, SmartCampusError, ValueError) as exc:
            row = {
                "algorithm": label,
                "category": category,
                "path": [],
                "edge_count": 0,
                "total_cost": 0.0,
                "expanded_count": 0,
                "expanded_nodes": [],
                "explanation": str(exc),
                "error": str(exc),
            }
            if include_trace:
                row["step_log"] = trace_log or []
            results.append(row)
    return results


def build_search_showcase_cases(graph: Optional[CampusGraph] = None) -> Dict[str, Any]:
    """Build structured routing case studies and guardrail diagnostics for the application UI.

    Args:
        graph: Optional pre-loaded CampusGraph instance.

    Returns:
        Dictionary with graph heuristic metadata and structured routing case studies.
    """
    active_graph = graph or CampusGraph()
    suitable, suit_msg = active_graph.is_heuristic_suitable()

    def _pack_runs(origin: str, destination: str) -> List[Dict[str, Any]]:
        """Run BFS, UCS, and A* between two landmarks and return compact summary rows."""
        out: List[Dict[str, Any]] = []
        for res in (
            bfs_search(active_graph, origin, destination),
            ucs_search(active_graph, origin, destination),
            astar_search(active_graph, origin, destination),
        ):
            out.append(
                {
                    "algorithm": res.algorithm_used,
                    "path": list(res.path),
                    "edges": res.edge_count,
                    "cost": res.total_cost,
                    "expanded": res.expanded_count,
                }
            )
        return out

    partial_graph = CampusGraph(
        graph_data={
            "nodes": {
                "A": {"x": 0, "y": 0},
                "B": {"x": None, "y": None},
                "C": {"x": 4, "y": 0},
            },
            "edges": [
                {"u": "A", "v": "B", "weight": 2},
                {"u": "B", "v": "C", "weight": 3},
                {"u": "A", "v": "C", "weight": 10},
            ],
        }
    )
    res_fb = find_route("A", "C", route_mode=RouteMode.SHORTEST_DISTANCE, graph=partial_graph)
    res_same = find_route("AI_Lab", "AI_Lab", route_mode=RouteMode.SHORTEST_DISTANCE, graph=active_graph)

    guardrails: List[Dict[str, str]] = [
        {
            "case": "Zero-Distance Route (AI_Lab → AI_Lab)",
            "outcome": f"0 hops · Cost {res_same.total_cost:.1f} · Path {res_same.path}",
            "status": "Handled",
        }
    ]
    try:
        find_route("Main_Gate", "Moon_Base", graph=active_graph)
    except UnknownLocationError as exc:
        guardrails.append(
            {
                "case": "Unknown Landmark ('Moon_Base')",
                "outcome": exc.message,
                "status": "Caught UnknownLocationError",
            }
        )

    iso_graph = CampusGraph(
        graph_data={
            "nodes": {
                "Start": {"x": 0, "y": 0},
                "Connected": {"x": 1, "y": 0},
                "Isolated_Island": {"x": 10, "y": 10},
            },
            "edges": [{"u": "Start", "v": "Connected", "weight": 1}],
        }
    )
    try:
        find_route("Start", "Isolated_Island", graph=iso_graph)
    except NoRouteError as exc:
        guardrails.append(
            {
                "case": "Disconnected Component ('Isolated_Island')",
                "outcome": exc.message,
                "status": "Caught NoRouteError",
            }
        )

    try:
        dls_search(active_graph, "Hostel", "AI_Lab", depth_limit=2)
    except NoRouteError as exc:
        guardrails.append(
            {
                "case": "Depth-Limited Cutoff (Hostel → AI_Lab, limit=2)",
                "outcome": str(exc.details or exc.message),
                "status": "Cutoff Verified",
            }
        )

    return {
        "graph_meta": {
            "nodes": len(active_graph.nodes),
            "edges": len(active_graph.edges),
            "k_scale": active_graph.k_scale,
            "heuristic_suitable": suitable,
            "heuristic_note": suit_msg,
        },
        "route_studies": [
            {
                "title": "Main Gate → AI Lab (Standard Campus Traverse)",
                "origin": "Main_Gate",
                "destination": "AI_Lab",
                "insight": "A* expands fewer landmarks than UCS while guaranteeing the exact optimal weighted distance.",
                "runs": _pack_runs("Main_Gate", "AI_Lab"),
            },
            {
                "title": "Hostel → AI Lab (Fewest Stops ≠ Lowest Distance)",
                "origin": "Hostel",
                "destination": "AI_Lab",
                "insight": "BFS picks Hostel → Cafeteria → Library → AI_Lab (3 hops, cost 7.0), whereas UCS and A* find Hostel → Cafeteria → Science_Block → AI_Lab (3 hops, cost 6.0).",
                "runs": _pack_runs("Hostel", "AI_Lab"),
            },
        ],
        "fallback_case": {
            "title": "Automatic UCS Policy Fallback (Missing Coordinates)",
            "selected_algorithm": res_fb.algorithm_used,
            "reason": res_fb.algorithm_reason,
            "path": list(res_fb.path),
            "cost": res_fb.total_cost,
        },
        "guardrails": guardrails,
    }
