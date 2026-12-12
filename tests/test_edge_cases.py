
import subprocess
import sys
from pathlib import Path

import pytest

from src.ann.predictor import PriorityPredictor
from src.common.enums import PipelineStatus, RequestType, Role
from src.common.exceptions import NoSolutionError, UnknownLocationError, ValidationError
from src.common.models import UserRequest
from src.csp.problem import CSPProblem
from src.csp.solver import solve
from src.logic.knowledge_base import KnowledgeBase
from src.preprocessing.validator import validate_request
from src.router.router import RequestRouter
from src.search.policy import find_route

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_edge_empty_and_wrong_type_inputs() -> None:
    """Empty dict, non-dict payloads, wrong rating types, and non-bool route_guidance raise ValidationError."""
    for bad in [{}, [], "string", None, 42]:
        with pytest.raises(ValidationError):
            validate_request(bad)  # type: ignore[arg-type]

    for bad_rating in [True, 2.5, "abc", None]:
        with pytest.raises(ValidationError):
            validate_request(
                {
                    "user_id": "Ali",
                    "role": "student",
                    "request_type": "Urgent_Service_Request",
                    "service_type": "medical",
                    "severity": bad_rating,
                    "time_sensitivity": 3,
                    "crowd_level": 2,
                    "origin": "Hostel",
                }
            )

    with pytest.raises(ValidationError):
        validate_request(
            {
                "user_id": "DrKhan",
                "role": "instructor",
                "request_type": "Booking_or_Scheduling",
                "resource_id": "Lab1",
                "group_id": "G3",
                "route_guidance": "yes",
            }
        )


def test_edge_whitespace_and_mixed_case_normalization() -> None:
    """Leading/trailing whitespace and mixed-case roles/locations normalize cleanly."""
    req = validate_request(
        {
            "user_id": "  Ali  ",
            "role": "  StUdEnT ",
            "request_type": "Navigation_Only",
            "origin": "  main_gate ",
            "destination": " ai_lab ",
            "route_mode": "shortest_distance",
        }
    )
    assert req.user_id == "Ali"
    assert req.role == Role.STUDENT
    assert req.origin == "Main_Gate"
    assert req.destination == "AI_Lab"


def test_edge_unknown_nodes_and_same_origin_destination() -> None:
    """Unknown nodes raise UnknownLocationError, and same origin==destination yields 0-edge route."""
    with pytest.raises(UnknownLocationError):
        validate_request(
            {
                "user_id": "Ali",
                "role": "student",
                "request_type": "Navigation_Only",
                "origin": "Main_Gate",
                "destination": "Moon_Base",
            }
        )

    route = find_route("Main_Gate", "Main_Gate", "shortest_distance")
    assert route.path == ["Main_Gate"]
    assert route.total_cost == 0.0


def test_edge_unsatisfiable_csp_and_unknown_kb_user() -> None:
    """Unsatisfiable CSP raises NoSolutionError; unknown KB user is denied by Logic."""
    kb = KnowledgeBase()
    unknown_req = UserRequest(
        request_id="EDGE-UNK",
        user_id="UnknownPerson99",
        role=Role.STUDENT,
        request_type=RequestType.ELIGIBILITY_CHECK,
        course_id="AI",
    )
    approval = kb.authorize(unknown_req)
    assert approval.approved is False
    assert "Unknown user" in approval.explanation

    fake_req = UserRequest(
        request_id="EDGE-CSP",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
    )
    problem = CSPProblem(request=fake_req, allowed_slots_override=["T1", "T2"])
    real_approval = kb.authorize(fake_req)
    with pytest.raises(NoSolutionError):
        solve(fake_req, real_approval, problem=problem)


def test_edge_missing_model_files_auto_regenerate_in_temp_dir(tmp_path: Path) -> None:
    """Missing model files in a temporary directory auto-train and save without touching data/models."""
    p_path = tmp_path / "perceptron_weights.json"
    m_path = tmp_path / "mlp_weights.json"
    assert not p_path.exists()
    assert not m_path.exists()

    predictor = PriorityPredictor(perceptron_model_path=p_path, mlp_model_path=m_path)
    assert p_path.exists()
    assert m_path.exists()
    assert predictor.mlp is not None
    assert predictor.perceptron is not None


def test_edge_missing_request_file_and_malformed_json(tmp_path: Path) -> None:
    """Missing request file and malformed JSON are handled cleanly as INVALID responses."""
    router = RequestRouter()

    missing_path = tmp_path / "does_not_exist.json"
    res_missing = router.process_file(missing_path)
    assert res_missing.status == PipelineStatus.INVALID
    assert res_missing.failed_at == "Preprocessing"

    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{bad json", encoding="utf-8")
    res_bad = router.process_file(bad_json)
    assert res_bad.status == PipelineStatus.INVALID
    assert res_bad.failed_at == "Preprocessing"

    proc = subprocess.run(
        [sys.executable, "main.py", "--request", str(bad_json)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0
    assert "Final Status:     INVALID" in proc.stdout

    # Directory path passed instead of a file returns INVALID cleanly
    res_dir = router.process_file(tmp_path)
    assert res_dir.status == PipelineStatus.INVALID
    assert res_dir.failed_at == "Preprocessing"

    # Binary non-UTF8 file returns INVALID cleanly
    bin_file = tmp_path / "binary.json"
    bin_file.write_bytes(b"\xff\xfe\x00\x80")
    res_bin = router.process_file(bin_file)
    assert res_bin.status == PipelineStatus.INVALID
    assert res_bin.failed_at == "Preprocessing"


def test_edge_non_string_fields_and_case_canonicalization() -> None:
    """Verify non-string fields raise ValidationError and course/resource IDs canonicalize."""
    for bad_payload in [
        {"user_id": 123, "role": "student", "request_type": "Eligibility_Check", "course_id": "AI"},
        {"user_id": "Ali", "role": "student", "request_type": "Eligibility_Check", "course_id": True},
        {
            "user_id": "DrKhan",
            "role": "instructor",
            "request_type": "Booking_or_Scheduling",
            "resource_id": "Lab1",
            "group_id": "G3",
            "destination": "AI_Lab",
        },
    ]:
        with pytest.raises(ValidationError):
            validate_request(bad_payload)

    req_elig = validate_request(
        {
            "user_id": "Ali",
            "role": "student",
            "request_type": "Eligibility_Check",
            "course_id": "ai",
        }
    )
    assert req_elig.course_id == "AI"

    req_book = validate_request(
        {
            "user_id": "DrKhan",
            "role": "instructor",
            "request_type": "Booking_or_Scheduling",
            "resource_id": "lab1",
            "group_id": "g3",
        }
    )
    assert req_book.resource_id == "Lab1"
    assert req_book.group_id == "G3"
