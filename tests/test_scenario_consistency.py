"""Scenario consistency test suite verifying KB, catalog, graph, and pipeline alignment."""

import json
from pathlib import Path

from src.common.enums import Role
from src.logic.knowledge_base import KnowledgeBase
from src.router.router import RequestRouter
from src.search.graph import CampusGraph

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_requests"


def test_scenario_consistency_across_kb_catalog_graph_and_outcomes() -> None:
    """Verify all sample scenarios align with KB roles, resource catalog, graph nodes, and expected outcomes."""
    kb = KnowledgeBase()
    graph = CampusGraph()
    router = RequestRouter()

    with open(PROJECT_ROOT / "data" / "campus_resources.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(SAMPLE_DIR / "expected_outcomes.json", "r", encoding="utf-8") as f:
        expected_outcomes = json.load(f)

    valid_resources = set(catalog["resources"].keys())
    valid_rooms = catalog["rooms"]
    valid_slots = set(catalog["slots"].keys())
    valid_groups = {"G1", "G2", "G3", "G4", "G5", "G6"}
    valid_nodes = set(graph.nodes.keys())

    deliberate_unknown_users = {"s2c_eligibility_unknown_zed.json", "s4b_urgent_unknown_zed.json"}
    deliberate_role_mismatches = {"s2d_eligibility_mismatch_sara.json", "s3d_booking_mismatch_sara.json"}

    sample_files = sorted(SAMPLE_DIR.glob("s*.json"))
    assert len(sample_files) == 15

    for filepath in sample_files:
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        req_id = payload["request_id"]
        user_id = payload["user_id"]
        role = payload["role"]

        # 1. User existence & claimed role in KB (except deliberate mismatch/unknown samples)
        role_ok, role_msg = kb.verify_role_consistency(user_id, Role(role))
        if filepath.name in deliberate_unknown_users:
            assert not role_ok and "Unknown user" in role_msg
        elif filepath.name in deliberate_role_mismatches:
            assert not role_ok and "Role mismatch" in role_msg
        else:
            assert role_ok, f"{filepath.name}: {role_msg}"

        # 2. Resource exists in catalog
        if "resource_id" in payload:
            assert payload["resource_id"] in valid_resources

        # 3. Group is G1..G6
        if "group_id" in payload:
            assert payload["group_id"] in valid_groups

        # 4. Slot is valid
        if "preferred_slot" in payload and payload["preferred_slot"] is not None:
            assert payload["preferred_slot"] in valid_slots

        # 5. Locations are graph nodes
        if "origin" in payload:
            assert payload["origin"] in valid_nodes
        if "destination" in payload:
            assert payload["destination"] in valid_nodes

        # 6 & 7. Executed/skipped modules and status match expected_outcomes.json
        response = router.process_file(filepath)
        exp = expected_outcomes[req_id]
        assert response.status.value == exp["expected_status"], filepath.name
        assert response.modules_executed == exp["expected_modules_executed"], filepath.name
        assert response.modules_skipped == exp["expected_modules_skipped"], filepath.name

        # 8. Allocated room supports requested resource type
        if response.allocation is not None:
            req_res_id = response.allocation.requested_resource
            req_res_type = catalog["resources"][req_res_id]["resource_type"]
            room_info = valid_rooms[response.allocation.allocated_room]
            assert req_res_type in room_info["supported_resource_types"]

        # 9. Route destination equals allocated room's location (when both CSP and Search ran)
        if response.allocation is not None and response.route is not None:
            assert response.route.path[-1] == response.allocation.room_location
