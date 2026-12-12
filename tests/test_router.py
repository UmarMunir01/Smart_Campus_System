"""Phase 7 Request Router, Pipeline Orchestration, and Final Response test suite.

Verifies:
1. Test-owned expected-pipelines table matches executed modules for every request type.
2. Skipped modules produce no sections in dict or formatted text output.
3. Logic denial halts pipeline before CSP (verified with spy call counter).
4. Execution order guarantees CSP never runs before authentic Logic approval.
5. Independence: changing ANN prediction or eligibility hint never alters Logic authorization.
6. Route destination strictly targets allocated room's physical location (verified with custom
   catalog where room location != resource home_location).
7. Route guidance branching across Booking (default False vs True), Urgent, and Full.
8. All four statuses (completed, denied, failed, invalid) including S2b completing as negative query.
9. Integration assertions on S5 validate ANN class and probability sum == 1.0 without hardcoding class.
"""

import json
from pathlib import Path

from src.common.enums import PipelineStatus, PriorityLevel
from src.common.models import PriorityResult
from src.csp.problem import CSPProblem
from src.csp.solver import solve as default_csp_solve
from src.response.builder import format_final_response
from src.router.router import RequestRouter


# Test-owned expected-pipelines table (kept separate from src/router/pipelines.py)
TEST_EXPECTED_PIPELINES = {
    ("Navigation_Only", False): ["Preprocessing", "Search", "Response"],
    ("Eligibility_Check", False): ["Preprocessing", "Logic", "Response"],
    ("Booking_or_Scheduling", False): ["Preprocessing", "Logic", "CSP", "Response"],
    ("Booking_or_Scheduling", True): ["Preprocessing", "Logic", "CSP", "Search", "Response"],
    ("Urgent_Service_Request", False): ["Preprocessing", "ANN", "Logic", "CSP", "Search", "Response"],
    ("Full_Service_Request", False): ["Preprocessing", "ANN", "Logic", "CSP", "Search", "Response"],
}


def load_sample_json(filename: str):
    """Load a sample request dictionary from data/sample_requests/."""
    path = Path(__file__).resolve().parent.parent / "data" / "sample_requests" / filename
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_expected_pipelines_table_and_skipped_sections():
    """Verify every request type runs its exact pipeline and omits skipped module sections."""
    router = RequestRouter()

    # 1. Navigation_Only (S1)
    r_s1 = router.process_request(load_sample_json("s1_navigation_ali.json"))
    assert r_s1.status == PipelineStatus.COMPLETED
    assert r_s1.modules_executed == TEST_EXPECTED_PIPELINES[("Navigation_Only", False)]
    d_s1 = r_s1.to_dict()
    assert "route" in d_s1
    assert "priority" not in d_s1 and "authorization" not in d_s1 and "allocation" not in d_s1
    txt_s1 = format_final_response(r_s1)
    assert "[SEARCH & CAMPUS NAVIGATION ROUTE]" in txt_s1
    assert "[PRIORITY PREDICTION" not in txt_s1
    assert "[CSP RESOURCE" not in txt_s1

    # 2. Eligibility_Check (S2a eligible & S2b ineligible both complete)
    r_s2a = router.process_request(load_sample_json("s2a_eligibility_ali.json"))
    assert r_s2a.status == PipelineStatus.COMPLETED
    assert r_s2a.modules_executed == TEST_EXPECTED_PIPELINES[("Eligibility_Check", False)]
    assert r_s2a.authorization.approved is True

    r_s2b = router.process_request(load_sample_json("s2b_eligibility_sara.json"))
    assert r_s2b.status == PipelineStatus.COMPLETED
    assert r_s2b.modules_executed == TEST_EXPECTED_PIPELINES[("Eligibility_Check", False)]
    assert r_s2b.authorization.approved is False
    assert "Completed(Sara, ProgrammingFundamentals)" in r_s2b.authorization.explanation

    # S2c (Zed unknown user) and S2d (Sara role mismatch) -> DENIED at Logic via Rejected/Explain
    r_s2c = router.process_request(load_sample_json("s2c_eligibility_unknown_zed.json"))
    assert r_s2c.status == PipelineStatus.DENIED
    assert r_s2c.failed_at == "Logic"
    assert r_s2c.modules_executed == TEST_EXPECTED_PIPELINES[("Eligibility_Check", False)]
    assert "Unknown user 'Zed'" in r_s2c.failure_reason

    r_s2d = router.process_request(load_sample_json("s2d_eligibility_mismatch_sara.json"))
    assert r_s2d.status == PipelineStatus.DENIED
    assert r_s2d.failed_at == "Logic"
    assert r_s2d.modules_executed == TEST_EXPECTED_PIPELINES[("Eligibility_Check", False)]
    assert "Role mismatch" in r_s2d.failure_reason

    # 3. Booking_or_Scheduling without route_guidance (S3a) -> Search skipped
    r_s3a = router.process_request(load_sample_json("s3a_booking_drkhan.json"))
    assert r_s3a.status == PipelineStatus.COMPLETED
    assert r_s3a.modules_executed == TEST_EXPECTED_PIPELINES[("Booking_or_Scheduling", False)]
    assert r_s3a.route is None
    d_s3a = r_s3a.to_dict()
    assert "authorization" in d_s3a and "allocation" in d_s3a
    assert "priority" not in d_s3a and "route" not in d_s3a

    # 4. Booking_or_Scheduling WITH route_guidance=True (S3f) -> Search executed
    r_s3f = router.process_request(load_sample_json("s3f_booking_with_route_drkhan.json"))
    assert r_s3f.status == PipelineStatus.COMPLETED
    assert r_s3f.modules_executed == TEST_EXPECTED_PIPELINES[("Booking_or_Scheduling", True)]
    assert r_s3f.route is not None
    assert r_s3f.route.path[0] == "Main_Gate"
    assert r_s3f.route.path[-1] == r_s3f.allocation.room_location

    # 5. Urgent_Service_Request (S4) -> always routes
    r_s4 = router.process_request(load_sample_json("s4_urgent_ali.json"))
    assert r_s4.status == PipelineStatus.COMPLETED
    assert r_s4.modules_executed == TEST_EXPECTED_PIPELINES[("Urgent_Service_Request", False)]
    assert r_s4.allocation.allocated_room == "Medical_Room_1"
    assert r_s4.allocation.room_location == "Medical_Center"
    assert r_s4.route is not None
    assert r_s4.route.path[0] == "Hostel"
    assert r_s4.route.path[-1] == "Medical_Center"
    assert abs(r_s4.route.total_cost - 3.0) < 1e-6

    # 6. Full_Service_Request (S5) -> always routes; assert valid ANN class & prob sum == 1.0
    r_s5 = router.process_request(load_sample_json("s5_full_drkhan.json"))
    assert r_s5.status == PipelineStatus.COMPLETED
    assert r_s5.modules_executed == TEST_EXPECTED_PIPELINES[("Full_Service_Request", False)]
    assert r_s5.route is not None
    assert r_s5.route.path[0] == "Main_Gate"
    assert r_s5.route.path[-1] == r_s5.allocation.room_location
    assert r_s5.priority.priority_level in list(PriorityLevel)
    assert abs(sum(r_s5.priority.probabilities.values()) - 1.0) < 1e-3
    assert "Perceptron baseline (not used for decisions)" in format_final_response(r_s5)


def test_logic_denial_stops_csp_and_marks_priority_informational():
    """Verify via spy that CSP never runs when Logic denies, and ANN priority becomes informational."""
    csp_calls = []

    def spy_csp(req, approval, problem=None):
        """Spy wrapper recording CSP invocation count."""
        csp_calls.append(req.request_id)
        return default_csp_solve(req, approval, problem=problem)

    router = RequestRouter(csp_solver_fn=spy_csp)

    # S3b Booking denied (Ali)
    r_s3b = router.process_request(load_sample_json("s3b_booking_ali.json"))
    assert r_s3b.status == PipelineStatus.DENIED
    assert r_s3b.failed_at == "Logic"
    assert "CSP" not in r_s3b.modules_executed
    assert "Search" not in r_s3b.modules_executed

    # S4b Urgent denied (Zed unknown user) -> ANN ran, labeled informational, CSP skipped
    r_s4b = router.process_request(load_sample_json("s4b_urgent_unknown_zed.json"))
    assert r_s4b.status == PipelineStatus.DENIED
    assert r_s4b.failed_at == "Logic"
    assert r_s4b.modules_executed == ["Preprocessing", "ANN", "Logic", "Response"]
    assert r_s4b.priority is not None and r_s4b.priority.is_informational is True
    assert "informational" in format_final_response(r_s4b).lower()

    # S5b Full denied (Ali) -> ANN ran, labeled informational, CSP skipped
    r_s5b = router.process_request(load_sample_json("s5b_full_denied_ali.json"))
    assert r_s5b.status == PipelineStatus.DENIED
    assert r_s5b.failed_at == "Logic"
    assert r_s5b.modules_executed == ["Preprocessing", "ANN", "Logic", "Response"]
    assert r_s5b.priority is not None and r_s5b.priority.is_informational is True

    assert len(csp_calls) == 0, f"CSP was called unexpectedly on denied requests: {csp_calls}"


def test_csp_never_runs_before_authentic_approval():
    """Verify execution trace proves Logic.authorize() always precedes CSP solve()."""
    call_order = []
    router = RequestRouter()
    orig_authorize = router.kb.authorize

    def tracked_authorize(req):
        """Wrapper tracking Logic.authorize execution order."""
        call_order.append("Logic.authorize")
        return orig_authorize(req)

    def tracked_csp(req, approval, problem=None):
        """Wrapper tracking CSP solve execution order."""
        call_order.append("CSP.solve")
        return default_csp_solve(req, approval, problem=problem)

    router.kb.authorize = tracked_authorize
    router.csp_solver_fn = tracked_csp

    res = router.process_request(load_sample_json("s3a_booking_drkhan.json"))
    assert res.status == PipelineStatus.COMPLETED
    assert call_order == ["Logic.authorize", "CSP.solve"]


def test_changing_ann_and_hint_never_alters_authorization():
    """Verify overriding ANN priority and eligibility_hint never changes Logic's decisions."""

    class FakePredictor:
        """Stub predictor forcing fixed priority regardless of input."""

        def __init__(self, forced_level: PriorityLevel):
            """Store forced priority level."""
            self.forced_level = forced_level

        def predict_priority(self, request, feature_vector=None, is_informational=False):
            """Return forced PriorityResult."""
            return PriorityResult(
                priority_level=self.forced_level,
                probabilities={self.forced_level.value: 1.0},
                binary_urgent=1 if self.forced_level == PriorityLevel.URGENT else 0,
                raw_score=1.0,
                explanation="Forced test prediction",
                is_informational=is_informational,
            )

    # 1. Force Urgent + hint=1 for Ali Full Service -> STILL DENIED
    router_ali = RequestRouter(predictor=FakePredictor(PriorityLevel.URGENT))
    router_ali.kb.eligibility_hint = lambda req: 1
    res_ali = router_ali.process_request(load_sample_json("s5b_full_denied_ali.json"))
    assert res_ali.status == PipelineStatus.DENIED
    assert res_ali.authorization.approved is False
    assert "CSP" not in res_ali.modules_executed

    # 2. Force Low + hint=0 for DrKhan Full Service -> STILL APPROVED
    router_drkhan = RequestRouter(predictor=FakePredictor(PriorityLevel.LOW))
    router_drkhan.kb.eligibility_hint = lambda req: 0
    res_drkhan = router_drkhan.process_request(load_sample_json("s5_full_drkhan.json"))
    assert res_drkhan.status == PipelineStatus.COMPLETED
    assert res_drkhan.authorization.approved is True
    assert "CSP" in res_drkhan.modules_executed


def test_route_targets_allocated_room_not_home_location(tmp_path):
    """Verify Search routes to allocated room's location even when it differs from resource home_location."""
    # Lab1 home_location is AI_Lab, but custom catalog puts the ONLY computer_lab room at Exam_Hall!
    custom_resources_data = {
        "resources": {
            "Lab1": {
                "resource_id": "Lab1",
                "resource_type": "computer_lab",
                "home_location": "AI_Lab",
            }
        },
        "rooms": {
            "Temp_Exam_Hall_Lab": {
                "room_id": "Temp_Exam_Hall_Lab",
                "location": "Exam_Hall",
                "supported_resource_types": ["computer_lab"],
            }
        },
        "slots": {
            "T1": {"slot_id": "T1", "order": 1, "label": "09:00-10:00"},
            "T2": {"slot_id": "T2", "order": 2, "label": "10:00-11:00"},
            "T3": {"slot_id": "T3", "order": 3, "label": "11:00-12:00"},
            "T4": {"slot_id": "T4", "order": 4, "label": "12:00-13:00"},
        },
    }
    res_file = tmp_path / "custom_resources.json"
    res_file.write_text(json.dumps(custom_resources_data), encoding="utf-8")

    # Need a single-variable CSP problem or custom CSP file where only G3 needs scheduling
    # (since 1 room cannot satisfy 6 concurrent groups in 4 slots if all need computer_lab)
    custom_csp_data = {
        "variables": ["G3"],
        "default_resource_type": "computer_lab",
        "inequality_constraints": [],
        "precedence_constraints": [],
        "unary_unavailable_slots": {},
        "room_exclusivity": True,
    }
    csp_file = tmp_path / "custom_csp.json"
    csp_file.write_text(json.dumps(custom_csp_data), encoding="utf-8")

    router = RequestRouter(
        resources_catalog=custom_resources_data["resources"],
        csp_problem_factory=lambda req: CSPProblem(
            request=req, csp_path=csp_file, resources_path=res_file
        ),
    )

    res = router.process_request(load_sample_json("s5_full_drkhan.json"))
    assert res.status == PipelineStatus.COMPLETED
    assert res.allocation.allocated_room == "Temp_Exam_Hall_Lab"
    assert res.allocation.room_location == "Exam_Hall"
    # Route MUST end at Exam_Hall (allocated room location), NOT AI_Lab (home_location)
    assert res.route.path[0] == "Main_Gate"
    assert res.route.path[-1] == "Exam_Hall"


def test_csp_failure_and_invalid_status_handling():
    """Verify CSP failure (S3e) skips Search with failed status, and invalid inputs return invalid status."""
    router = RequestRouter()

    # S3e: CSP failure -> Search skipped, status=failed, failed_at=CSP
    r_s3e = router.process_request(load_sample_json("s3e_booking_csp_failure_drkhan.json"))
    assert r_s3e.status == PipelineStatus.FAILED
    assert r_s3e.failed_at == "CSP"
    assert "Search" not in r_s3e.modules_executed
    assert r_s3e.route is None
    assert "G4 < G3" in r_s3e.failure_reason

    # Invalid input -> status=invalid, failed_at=Preprocessing
    r_inv = router.process_request(load_sample_json("invalid_room_supplied.json"))
    assert r_inv.status == PipelineStatus.INVALID
    assert r_inv.failed_at == "Preprocessing"
    assert r_inv.modules_executed == ["Preprocessing", "Response"]
    assert "room" in r_inv.failure_reason.lower()
