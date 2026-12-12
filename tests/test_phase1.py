"""Phase 1 foundational tests.

Tests:
1. Import of all core modules and packages.
2. Custom exception classes and serialization.
3. Enums parsing and alias handling.
4. Data model creation, feature vector formatting, and serialization.
5. Logging initialization and file writing in project root logs/.
"""

import logging

from src.common.enums import (
    PipelineStatus,
    RequestType,
    Role,
    RouteMode,
    ServiceType,
)
from src.common.exceptions import (
    KBConsistencyError,
    NoRouteError,
    NoSolutionError,
    SmartCampusError,
    UnknownLocationError,
    ValidationError,
)
from src.common.logging_setup import get_project_root, setup_logging
from src.common.models import (
    FeatureVector,
    FinalResponse,
    RouteResult,
    UserRequest,
)


def test_package_imports():
    """Verify that all application subpackages can be cleanly imported."""
    import src
    import src.ann
    import src.common
    import src.csp
    import src.logic
    import src.preprocessing
    import src.response
    import src.router
    import src.search
    import src.ui

    assert src is not None
    assert src.common is not None


def test_exceptions_hierarchy():
    """Verify custom exceptions inherit from SmartCampusError and format dictionaries."""
    val_err = ValidationError("Field missing", details="user_id is required")
    assert isinstance(val_err, SmartCampusError)
    d = val_err.to_dict()
    assert d["error_type"] == "ValidationError"
    assert d["message"] == "Field missing"
    assert d["details"] == "user_id is required"

    loc_err = UnknownLocationError("Atlantis")
    assert "Atlantis" in str(loc_err)

    route_err = NoRouteError("Main_Gate", "AI_Lab")
    assert route_err.origin == "Main_Gate"
    assert route_err.destination == "AI_Lab"

    sol_err = NoSolutionError("Domain exhausted", blocking_constraint="G4 < G3")
    assert sol_err.blocking_constraint == "G4 < G3"

    kb_err = KBConsistencyError("Duplicate role assignment")
    assert "Duplicate" in kb_err.message


def test_enums_parsing():
    """Verify string parsing and aliases for enums."""
    assert Role.from_string("STUDENT") == Role.STUDENT
    assert Role.from_string("Instructor ") == Role.INSTRUCTOR
    assert Role.from_string("staff") == Role.STAFF

    assert (
        RequestType.from_string("navigation only") == RequestType.NAVIGATION_ONLY
    )
    assert (
        RequestType.from_string("urgent-service-request")
        == RequestType.URGENT_SERVICE_REQUEST
    )
    assert (
        RequestType.from_string("booking_or_scheduling")
        == RequestType.BOOKING_OR_SCHEDULING
    )

    assert RouteMode.from_string("fewest_stops") == RouteMode.FEWEST_STOPS
    assert RouteMode.from_string("shortest_distance") == RouteMode.SHORTEST_DISTANCE
    assert ServiceType.from_string("medical") == ServiceType.MEDICAL


def test_feature_vector_order_and_length():
    """Verify feature vector converts to a 7-element float list in exact x1..x7 order."""
    fv = FeatureVector(
        role_code=0.0,
        request_type_code=0.75,
        severity_norm=1.0,
        time_sensitivity_norm=0.75,
        crowd_norm=0.25,
        distance_norm=0.5,
        eligibility_hint=1.0,
    )
    lst = fv.to_list()
    assert len(lst) == 7
    assert lst == [0.0, 0.75, 1.0, 0.75, 0.25, 0.5, 1.0]


def test_models_and_final_response():
    """Verify final response constructs cleanly and serializes only executed modules."""
    user_req = UserRequest(
        request_id="REQ-001",
        user_id="Ali",
        role=Role.STUDENT,
        request_type=RequestType.NAVIGATION_ONLY,
        origin="Main_Gate",
        destination="AI_Lab",
        route_mode=RouteMode.FEWEST_STOPS,
    )
    assert user_req.to_dict()["request_id"] == "REQ-001"

    route_res = RouteResult(
        algorithm_used="BFS",
        algorithm_reason="Fewest stops requested",
        path=["Main_Gate", "Parking", "Science_Block", "AI_Lab"],
        edge_count=3,
        total_cost=6.0,
        expanded_nodes=["Main_Gate", "Admin_Block", "Bus_Stop", "Hostel", "Parking", "Science_Block", "AI_Lab"],
        expanded_count=7,
        explanation="BFS reached target in 3 hops.",
    )

    resp = FinalResponse(
        request_id="REQ-001",
        user_id="Ali",
        role="student",
        request_type="Navigation_Only",
        status=PipelineStatus.COMPLETED,
        modules_executed=["Preprocessing", "Search", "Response"],
        modules_skipped=["ANN", "Logic", "CSP"],
        route=route_res,
        explanation="Navigation successfully computed.",
    )
    d = resp.to_dict()
    assert d["status"] == "completed"
    assert "route" in d
    assert "priority" not in d
    assert "allocation" not in d
    assert "authorization" not in d
    assert d["modules_executed"] == ["Preprocessing", "Search", "Response"]


def test_logging_file_creation(tmp_path):
    """Verify logging writes to a project-local log file."""
    root = get_project_root()
    logger = setup_logging(log_file_name="test_phase1.log", level=logging.DEBUG)
    logger.info("Test message for Phase 1 verification")
    log_file = root / "logs" / "test_phase1.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "Test message for Phase 1 verification" in content
