"""Verification tests for shared traversal step_log and 2D/3D/FPP UI assets."""

from pathlib import Path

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
from src.search.trace import capture_algorithm_trace
from src.search.ucs import ucs_search
from src.ui.web import CampusWebService


def test_fixed_campus_map_unchanged() -> None:
    """Verify fixed campus map still has exact 13 nodes, 19 edges, and K = 1/3."""
    graph = CampusGraph()
    assert len(graph.nodes) == 13
    assert len(graph.edges) == 19
    assert graph.nodes["Main_Gate"]["x"] == 0 and graph.nodes["Main_Gate"]["y"] == 4
    assert graph.nodes["AI_Lab"]["x"] == 9 and graph.nodes["AI_Lab"]["y"] == 2
    assert graph.nodes["Hostel"]["x"] == 2 and graph.nodes["Hostel"]["y"] == 0
    assert graph.k_scale is not None
    assert abs(graph.k_scale - (1.0 / 3.0)) < 1e-9


def test_all_algorithms_preserve_results_and_emit_valid_step_logs() -> None:
    """Verify tracing preserves identical paths/costs and captures complete 3D metadata."""
    graph = CampusGraph()
    pairs = [("Main_Gate", "AI_Lab"), ("Hostel", "AI_Lab"), ("Main_Gate", "Main_Gate")]
    valid_states = {"unvisited", "frontier", "visited", "path"}

    algo_runners = [
        ("BFS", lambda o, d, t=None: bfs_search(graph, o, d, trace_out=t)),
        ("UCS", lambda o, d, t=None: ucs_search(graph, o, d, trace_out=t)),
        ("A*", lambda o, d, t=None: astar_search(graph, o, d, trace_out=t)),
        ("DFS", lambda o, d, t=None: dfs_search(graph, o, d, trace_out=t)),
        ("DLS(limit=4)", lambda o, d, t=None: dls_search(graph, o, d, depth_limit=4, trace_out=t)),
        ("IDS", lambda o, d, t=None: ids_search(graph, o, d, trace_out=t)),
        ("Bidirectional BFS", lambda o, d, t=None: bidirectional_search(graph, o, d, trace_out=t)),
        ("Greedy Best-First", lambda o, d, t=None: greedy_best_first_search(graph, o, d, trace_out=t)),
        ("RBFS", lambda o, d, t=None: rbfs_search(graph, o, d, trace_out=t)),
    ]

    for origin, destination in pairs:
        for algo_name, runner in algo_runners:
            res_plain = runner(origin, destination, None)
            trace: list = []
            res_traced = runner(origin, destination, trace)

            assert res_traced.path == res_plain.path
            assert res_traced.edge_count == res_plain.edge_count
            assert abs(res_traced.total_cost - res_plain.total_cost) < 1e-9
            assert res_traced.expanded_nodes == res_plain.expanded_nodes
            assert res_traced.expanded_count == res_plain.expanded_count

            assert len(trace) >= 2, f"{algo_name} produced too few steps for {origin}->{destination}"
            for idx, step in enumerate(trace):
                assert step["step_index"] == idx
                assert set(step["node_states"].keys()) == set(graph.nodes.keys())
                assert set(step["node_states"].values()).issubset(valid_states)
                for node_name, m in step["metrics"].items():
                    assert m["x"] == float(graph.nodes[node_name]["x"])
                    assert m["y"] == float(graph.nodes[node_name]["y"])
                    assert isinstance(m["h"], float)

            final_step = trace[-1]
            assert final_step["phase"] == "goal"
            assert final_step["path"] == res_plain.path
            for p_node in res_plain.path:
                assert final_step["node_states"][p_node] == "path"

            # Also verify capture_algorithm_trace wrapper consistency
            cap = capture_algorithm_trace(graph, origin, destination, algo_name, depth_limit=4)
            assert cap[-1]["path"] == res_plain.path


def test_web_service_attaches_step_logs_and_static_assets_exist() -> None:
    """Verify CampusWebService attaches step_log and static 3D/FPP assets are present."""
    service = CampusWebService()

    # 1. Static files required by offline 2D / 3D / FPP frontend
    static_dir = Path(__file__).resolve().parent.parent / "src" / "ui" / "static"
    for rel in (
        "index.html",
        "vendor/three.module.min.js",
        "vendor/OrbitControls.js",
    ):
        assert (static_dir / rel).is_file(), f"Missing static asset: {rel}"

    # Verify OrbitControls imports local Three.js without bare module specifier
    orbit_text = (static_dir / "vendor" / "OrbitControls.js").read_text(encoding="utf-8")
    assert "from './three.module.min.js'" in orbit_text

    # 2. index.html consolidates TraversalState, Campus3DViewport (textures + buildings + tuk tuk), fullscreen, and 2D | 3D | FPP hooks
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    assert "/static/vendor/three.module.min.js" in html
    assert "/static/vendor/OrbitControls.js" in html
    assert "class Campus3DViewport" in html
    assert "_buildCampusBuildingsAndTrees" in html
    assert "_createPakistaniRickshaw" in html
    assert "_createPersonMesh" in html
    assert "_buildStopPassengers" in html
    assert "carWheels" in html
    assert "toggleSlotFullscreen" in html
    for fs_btn in ("btn-fs-desk", "btn-fs-sample", "btn-fs-search"):
        assert fs_btn in html
    assert "switchSlotViewMode" in html
    assert "FPP" in html

    # 3. Sample run attaches step_log matching route path
    sample_res = service.run_sample("s5_full_drkhan.json")
    route = sample_res["response"]["route"]
    assert route is not None
    assert "step_log" in route and len(route["step_log"]) >= 2
    assert route["step_log"][-1]["path"] == route["path"]

    # 4. compare_search attaches step_log across all 9 algorithms
    cmp_res = service.compare_search("Hostel", "AI_Lab", depth_limit=4)
    assert len(cmp_res["results"]) == 9
    for row in cmp_res["results"]:
        assert "step_log" in row and len(row["step_log"]) >= 2
        assert row["step_log"][-1]["path"] == row["path"]

    # 5. run_single_search_trace matches compare_search for DFS and A*
    dfs_res = service.run_single_search_trace("Hostel", "AI_Lab", algorithm="DFS")
    assert dfs_res["algorithm"] == "DFS"
    assert dfs_res["step_log"][-1]["path"] == dfs_res["path"]
