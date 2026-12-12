"""Phase 6 Search and Navigation test suite.

Verifies:
1. Dynamic computation of heuristic scale factor K (~1/3) from loaded graph.
2. Independent Floyd-Warshall all-pairs shortest-path verification across all 156 ordered pairs.
3. A* cost equals UCS cost and true shortest path for all 156 pairs.
4. Admissibility and triangle-inequality consistency for every node, edge, and goal.
5. Explored-node tracking invariants (no duplicates, start->goal, contains path, matches counter).
6. BFS demonstrations (Main_Gate->AI_Lab: 3 edges; Hostel->AI_Lab: BFS cost 7 vs UCS/A* cost 6).
7. Policy fallback to UCS when coordinates are missing or heuristic validation fails.
8. UnknownLocationError, same origin/destination trivial route, and NoRouteError on isolated node.
9. Search demo script execution.
"""

import math
import pytest

from src.common.enums import RouteMode
from src.common.exceptions import NoRouteError, UnknownLocationError
from src.search.astar import astar_search
from src.search.bfs import bfs_search
from src.search.demo import run_search_demo
from src.search.graph import CampusGraph
from src.search.policy import find_route
from src.search.ucs import ucs_search


def compute_floyd_warshall_reference(graph: CampusGraph):
    """Independent all-pairs shortest-path reference algorithm for test verification.

    Args:
        graph: Loaded CampusGraph instance.

    Returns:
        Nested dictionary dist[u][v] containing exact shortest weighted costs.
    """
    nodes = list(graph.nodes.keys())
    dist = {u: {v: math.inf for v in nodes} for u in nodes}
    for u in nodes:
        dist[u][u] = 0.0
    for edge in graph.edges:
        u, v, w = edge["u"], edge["v"], float(edge["weight"])
        dist[u][v] = min(dist[u][v], w)
        dist[v][u] = min(dist[v][u], w)

    for k in nodes:
        for i in nodes:
            for j in nodes:
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
    return dist


def verify_path_edges_and_sum(graph: CampusGraph, path, reported_cost):
    """Verify every step in path is a valid edge and edge weights sum to reported_cost."""
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        nbrs = dict(graph.get_neighbors(u))
        assert v in nbrs, f"Invalid edge {u} -> {v} in returned path {path}"
        total += nbrs[v]
    assert abs(total - reported_cost) < 1e-9


def verify_expanded_tracking(result):
    """Verify expanded_nodes invariants on a RouteResult."""
    expanded = result.expanded_nodes
    assert len(expanded) == len(set(expanded)), f"Duplicate nodes expanded: {expanded}"
    assert expanded[0] == result.path[0], "Expanded list must start with origin"
    assert expanded[-1] == result.path[-1], "Expanded list must end with destination"
    for node in result.path:
        assert node in expanded, f"Path node '{node}' missing from expanded list"
    assert len(expanded) == result.expanded_count


def test_k_scale_computed_from_graph():
    """Verify K is computed dynamically from loaded graph (~1/3) and never hardcoded."""
    graph = CampusGraph()
    assert graph.k_scale is not None
    # On campus map, Main_Gate(0,4) to Bus_Stop(0,1) has dist=3.0 and weight=1 -> K = 1/3
    assert abs(graph.k_scale - (1.0 / 3.0)) < 1e-9

    # Test with scaled weights to prove dynamic computation
    custom_data = {
        "nodes": {"X": {"x": 0, "y": 0}, "Y": {"x": 2, "y": 0}},
        "edges": [{"u": "X", "v": "Y", "weight": 5}],
    }
    custom_graph = CampusGraph(graph_data=custom_data)
    assert abs(custom_graph.k_scale - 2.5) < 1e-9


def test_all_156_ordered_pairs_astar_vs_ucs_and_reference():
    """Verify all-pairs optimality, admissibility, consistency, and tracking invariants across all 156 pairs."""
    graph = CampusGraph()
    nodes = sorted(list(graph.nodes.keys()))
    assert len(nodes) == 13
    ref_dist = compute_floyd_warshall_reference(graph)

    pair_count = 0
    for origin in nodes:
        for destination in nodes:
            if origin == destination:
                continue
            pair_count += 1

            res_ucs = ucs_search(graph, origin, destination)
            res_astar = astar_search(graph, origin, destination)

            true_cost = ref_dist[origin][destination]
            assert abs(res_ucs.total_cost - true_cost) < 1e-9
            assert abs(res_astar.total_cost - true_cost) < 1e-9
            assert abs(res_astar.total_cost - res_ucs.total_cost) < 1e-9

            verify_path_edges_and_sum(graph, res_ucs.path, res_ucs.total_cost)
            verify_path_edges_and_sum(graph, res_astar.path, res_astar.total_cost)

            verify_expanded_tracking(res_ucs)
            verify_expanded_tracking(res_astar)

    assert pair_count == 156


def test_heuristic_admissibility_and_consistency():
    """Verify admissibility h(n, goal) <= true_cost and consistency h(u, goal) <= w(u,v) + h(v, goal)."""
    graph = CampusGraph()
    nodes = sorted(list(graph.nodes.keys()))
    ref_dist = compute_floyd_warshall_reference(graph)
    tol = 1e-9

    for goal in nodes:
        assert abs(graph.heuristic(goal, goal)) < tol
        for n in nodes:
            h_val = graph.heuristic(n, goal)
            assert h_val <= ref_dist[n][goal] + tol, (
                f"Admissibility failed: h({n}, {goal})={h_val} > {ref_dist[n][goal]}"
            )

        for edge in graph.edges:
            u, v, w = edge["u"], edge["v"], float(edge["weight"])
            hu = graph.heuristic(u, goal)
            hv = graph.heuristic(v, goal)
            assert hu <= w + hv + tol
            assert hv <= w + hu + tol


def test_bfs_demonstrations():
    """Verify Main_Gate->AI_Lab (3 edges, cost 6) and Hostel->AI_Lab (BFS cost 7 vs UCS/A* cost 6)."""
    graph = CampusGraph()

    # Main_Gate to AI_Lab
    res_bfs1 = bfs_search(graph, "Main_Gate", "AI_Lab")
    assert res_bfs1.edge_count == 3
    assert res_bfs1.path == ["Main_Gate", "Parking", "Science_Block", "AI_Lab"]
    assert abs(res_bfs1.total_cost - 6.0) < 1e-9
    verify_expanded_tracking(res_bfs1)

    # Hostel to AI_Lab: fewest stops is not cheapest
    res_bfs2 = bfs_search(graph, "Hostel", "AI_Lab")
    res_ucs2 = ucs_search(graph, "Hostel", "AI_Lab")
    res_astar2 = astar_search(graph, "Hostel", "AI_Lab")

    assert res_bfs2.edge_count == 3
    assert res_bfs2.path == ["Hostel", "Cafeteria", "Library", "AI_Lab"]
    assert abs(res_bfs2.total_cost - 7.0) < 1e-9
    verify_expanded_tracking(res_bfs2)

    assert res_ucs2.path == ["Hostel", "Cafeteria", "Science_Block", "AI_Lab"]
    assert abs(res_ucs2.total_cost - 6.0) < 1e-9
    assert res_astar2.path == ["Hostel", "Cafeteria", "Science_Block", "AI_Lab"]
    assert abs(res_astar2.total_cost - 6.0) < 1e-9


def test_policy_selection_and_ucs_fallback():
    """Verify find_route selects BFS, A*, or falls back to UCS when heuristic is unsuitable."""
    graph = CampusGraph()

    # Fewest stops -> BFS
    res_few = find_route("Hostel", "AI_Lab", route_mode=RouteMode.FEWEST_STOPS, graph=graph)
    assert res_few.algorithm_used == "BFS"

    # Shortest distance with valid heuristic -> A*
    res_short = find_route("Hostel", "AI_Lab", route_mode=RouteMode.SHORTEST_DISTANCE, graph=graph)
    assert res_short.algorithm_used == "A*"

    # Missing coordinates -> UCS fallback with explanation
    bad_coords_data = {
        "nodes": {
            "A": {"x": 0, "y": 0},
            "B": {"x": None, "y": 0},
            "C": {"x": 5, "y": 0},
        },
        "edges": [
            {"u": "A", "v": "B", "weight": 2},
            {"u": "B", "v": "C", "weight": 2},
            {"u": "A", "v": "C", "weight": 10},
        ],
    }
    bad_graph = CampusGraph(graph_data=bad_coords_data)
    res_fb = find_route("A", "C", route_mode=RouteMode.SHORTEST_DISTANCE, graph=bad_graph)
    assert res_fb.algorithm_used == "UCS"
    assert "fallback" in res_fb.algorithm_reason.lower()
    assert abs(res_fb.total_cost - 4.0) < 1e-9


def test_edge_cases_unknown_same_and_unreachable():
    """Verify UnknownLocationError, same-node trivial route, and NoRouteError on isolated node."""
    graph = CampusGraph()

    # Unknown location
    with pytest.raises(UnknownLocationError):
        find_route("Main_Gate", "Atlantis", graph=graph)
    with pytest.raises(UnknownLocationError):
        find_route("Atlantis", "Main_Gate", graph=graph)

    # Same origin and destination
    for mode in (RouteMode.FEWEST_STOPS, RouteMode.SHORTEST_DISTANCE):
        res_same = find_route("Library", "Library", route_mode=mode, graph=graph)
        assert res_same.path == ["Library"]
        assert res_same.edge_count == 0
        assert res_same.total_cost == 0.0
        assert res_same.expanded_nodes == ["Library"]
        assert res_same.expanded_count == 1

    # Unreachable isolated node
    iso_data = {
        "nodes": {
            "A": {"x": 0, "y": 0},
            "B": {"x": 1, "y": 0},
            "Z": {"x": 5, "y": 5},
        },
        "edges": [{"u": "A", "v": "B", "weight": 1}],
    }
    iso_graph = CampusGraph(graph_data=iso_data)
    with pytest.raises(NoRouteError):
        bfs_search(iso_graph, "A", "Z")
    with pytest.raises(NoRouteError):
        ucs_search(iso_graph, "A", "Z")
    with pytest.raises(NoRouteError):
        astar_search(iso_graph, "A", "Z")


def test_search_demo_runs_cleanly(tmp_path):
    """Verify run_search_demo generates docs/outputs/search_demo.txt."""
    out_file = tmp_path / "search_demo.txt"
    text = run_search_demo(output_path=out_file)
    assert out_file.exists()
    assert "Computed Heuristic Scale K" in text
    assert "Hostel -> AI_Lab" in text
    assert "UCS fallback" in text or "Fallback to UCS" in text
    assert "DEMO 5: Master Diagram Comparison Search" in text
    assert "[DFS]" in text
    assert "[IDS]" in text
    assert "[Bidirectional BFS]" in text
    assert "[Greedy Best-First]" in text
    assert "[RBFS]" in text


def test_comparison_search_algorithms():
    """Verify Master Diagram comparison algorithms (DFS, DLS, IDS, Bidirectional, Greedy, RBFS)."""
    from src.search.comparison import (
        bidirectional_search,
        dfs_search,
        dls_search,
        greedy_best_first_search,
        ids_search,
        rbfs_search,
    )

    graph = CampusGraph()
    pairs = [("Main_Gate", "AI_Lab"), ("Hostel", "AI_Lab"), ("Medical_Center", "Seminar_Room")]
    for origin, destination in pairs:
        res_bfs = bfs_search(graph, origin, destination)
        res_ucs = ucs_search(graph, origin, destination)

        res_dfs = dfs_search(graph, origin, destination)
        verify_path_edges_and_sum(graph, res_dfs.path, res_dfs.total_cost)
        assert res_dfs.path[0] == origin and res_dfs.path[-1] == destination

        res_dls = dls_search(graph, origin, destination, depth_limit=5)
        verify_path_edges_and_sum(graph, res_dls.path, res_dls.total_cost)
        assert res_dls.edge_count <= 5

        res_ids = ids_search(graph, origin, destination)
        verify_path_edges_and_sum(graph, res_ids.path, res_ids.total_cost)
        assert res_ids.edge_count == res_bfs.edge_count

        res_bi = bidirectional_search(graph, origin, destination)
        verify_path_edges_and_sum(graph, res_bi.path, res_bi.total_cost)
        assert res_bi.edge_count == res_bfs.edge_count

        res_greedy = greedy_best_first_search(graph, origin, destination)
        verify_path_edges_and_sum(graph, res_greedy.path, res_greedy.total_cost)
        assert res_greedy.path[0] == origin and res_greedy.path[-1] == destination

        res_rbfs = rbfs_search(graph, origin, destination)
        verify_path_edges_and_sum(graph, res_rbfs.path, res_rbfs.total_cost)
        assert abs(res_rbfs.total_cost - res_ucs.total_cost) < 1e-9

    # DLS cutoff case raises NoRouteError cleanly
    with pytest.raises(NoRouteError):
        dls_search(graph, "Main_Gate", "Seminar_Room", depth_limit=1)

    # RBFS matches optimal cost across all 156 ordered pairs
    nodes = sorted(list(graph.nodes.keys()))
    ref_dist = compute_floyd_warshall_reference(graph)
    for u in nodes:
        for v in nodes:
            if u != v:
                rbfs_res = rbfs_search(graph, u, v)
                assert abs(rbfs_res.total_cost - ref_dist[u][v]) < 1e-9
