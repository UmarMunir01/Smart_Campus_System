"""Phase 5 CSP Scheduler test suite.

Verifies:
1. Valid solutions satisfy every diagram and design constraint.
2. Each constraint type is validated individually by validate_assignment.
3. Precedence direction (G4 < G3) strictly enforced.
4. Deterministic solver behavior.
5. NoSolutionError cases (2 slots available; G3 preferred slot T1).
6. Strict Logic gatekeeper enforcement: refuses None, denied, forged, or mismatched ApprovalResult.
7. Allocated room always supports the requested resource's type.
8. Scenario S3a gives G3 = T2 and G4 = T1.
9. Scenario S3c allocates Seminar_Room_1 to G5.
10. All five CSP demonstrations run cleanly.
"""

import pytest

from src.common.enums import RequestType, Role
from src.common.exceptions import NoSolutionError
from src.common.models import ApprovalResult, UserRequest
from src.csp.constraints import validate_assignment
from src.csp.demo import run_csp_demo
from src.csp.problem import CSPProblem
from src.csp.solver import CSPSolver, solve
from src.logic.knowledge_base import KnowledgeBase


def test_s3a_booking_drkhan_gives_g3_t2_and_g4_t1():
    """Verify Scenario S3a allocates T2 to G3 and forces G4 to T1 via precedence."""
    kb = KnowledgeBase()
    req = UserRequest(
        request_id="REQ-S3A",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T2",
    )
    approval = kb.authorize(req)
    assert approval.approved

    res = solve(req, approval)
    assert res.requested_resource == "Lab1"
    assert res.resource_type == "computer_lab"
    assert res.allocated_slot == "T2"
    assert res.allocated_room in {"AI_Lab_Room_1", "AI_Lab_Room_2", "Science_Lab_1"}
    assert res.room_location in {"AI_Lab", "Science_Block"}

    # Check G3 = T2 and G4 = T1 in full assignment
    assert res.full_assignment["G3"][0] == "T2"
    assert res.full_assignment["G4"][0] == "T1"

    # Full assignment passes all constraints
    problem = CSPProblem(request=req)
    assert validate_assignment(res.full_assignment, problem) == []


def test_s3c_booking_hina_gives_seminar_room_1():
    """Verify Scenario S3c allocates Seminar_Room_1 to G5 for SeminarSpace1."""
    kb = KnowledgeBase()
    req = UserRequest(
        request_id="REQ-S3C",
        user_id="Hina",
        role=Role.STAFF,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="SeminarSpace1",
        group_id="G5",
    )
    approval = kb.authorize(req)
    assert approval.approved

    res = solve(req, approval)
    assert res.requested_resource == "SeminarSpace1"
    assert res.resource_type == "seminar_space"
    assert res.allocated_room == "Seminar_Room_1"
    assert res.room_location == "Seminar_Room"

    problem = CSPProblem(request=req)
    assert validate_assignment(res.full_assignment, problem) == []


def test_individual_constraint_violations():
    """Verify validate_assignment detects each constraint type individually."""
    problem = CSPProblem()
    base_valid = {
        "G1": ("T1", "AI_Lab_Room_1"),
        "G2": ("T2", "AI_Lab_Room_1"),
        "G3": ("T4", "AI_Lab_Room_1"),
        "G4": ("T3", "AI_Lab_Room_1"),
        "G5": ("T1", "AI_Lab_Room_2"),
        "G6": ("T2", "AI_Lab_Room_2"),
    }
    assert validate_assignment(base_valid, problem) == []

    # 1. Examiner clash (G1 != G3)
    examiner_clash = dict(base_valid)
    examiner_clash["G1"] = ("T4", "AI_Lab_Room_2")
    errs = validate_assignment(examiner_clash, problem)
    assert any("Examiner clash" in e and "G1" in e and "G3" in e for e in errs)

    # 2. Supervisor clash (G2 != G5)
    supervisor_clash = dict(base_valid)
    supervisor_clash["G5"] = ("T2", "Science_Lab_1")
    errs = validate_assignment(supervisor_clash, problem)
    assert any("Supervisor clash" in e and "G2" in e and "G5" in e for e in errs)

    # 3. Precedence direction violation (G4 < G3)
    prec_bad = dict(base_valid)
    prec_bad["G4"] = ("T4", "Science_Lab_1")
    prec_bad["G3"] = ("T3", "Science_Lab_1")
    errs = validate_assignment(prec_bad, problem)
    assert any("Precedence" in e and "G4" in e and "G3" in e for e in errs)

    # 4. Room exclusivity violation
    room_clash = dict(base_valid)
    room_clash["G5"] = ("T1", "AI_Lab_Room_1")  # Same as G1
    errs = validate_assignment(room_clash, problem)
    assert any("Room exclusivity" in e and "G1" in e and "G5" in e for e in errs)

    # 5. Unary unavailability (G2 in T1)
    unavail_bad = dict(base_valid)
    unavail_bad["G2"] = ("T1", "Science_Lab_1")
    errs = validate_assignment(unavail_bad, problem)
    assert any("unavailable" in e and "G2" in e and "T1" in e for e in errs)

    # 6. Incompatible room type
    type_bad = dict(base_valid)
    type_bad["G1"] = ("T1", "Seminar_Room_1")  # seminar_space instead of computer_lab
    errs = validate_assignment(type_bad, problem)
    assert any("Room compatibility violation" in e and "G1" in e for e in errs)


def test_determinism_between_runs():
    """Verify solver produces identical solutions across repeated calls."""
    kb = KnowledgeBase()
    req = UserRequest(
        request_id="REQ-DET",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T2",
    )
    approval = kb.authorize(req)
    res1 = solve(req, approval)
    res2 = solve(req, approval)
    assert res1.full_assignment == res2.full_assignment
    assert res1.allocated_room == res2.allocated_room
    assert res1.allocated_slot == res2.allocated_slot


def test_no_solution_error_cases():
    """Verify NoSolutionError cases (d) 2-slot exhaustion and (e) G3 preferred slot T1."""
    # Case (d): Only 2 slots available
    prob_2slots = CSPProblem(allowed_slots_override=["T1", "T2"])
    solver = CSPSolver(use_mrv=True, use_fc=True)
    with pytest.raises(NoSolutionError) as exc_2:
        solver.solve_problem(prob_2slots)
    assert solver.nodes_explored > 0 and solver.backtracks > 0
    assert "G1, G2, G4 pairwise different" in str(exc_2.value) or "Triangle" in str(exc_2.value)

    # Case (e): G3 preferred slot is T1 (nothing precedes T1 for G4 < G3)
    kb = KnowledgeBase()
    req_s3e = UserRequest(
        request_id="REQ-S3E",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T1",
    )
    approval = kb.authorize(req_s3e)
    with pytest.raises(NoSolutionError) as exc_t1:
        solve(req_s3e, approval)
    assert "G4 < G3" in str(exc_t1.value) or "Precedence" in str(exc_t1.value)


def test_csp_refuses_without_authentic_matching_approval():
    """Verify CSP refuses None, denied, forged, or mismatched user/resource ApprovalResults."""
    kb = KnowledgeBase()
    req_drkhan = UserRequest(
        request_id="REQ-G1",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
    )

    # 1. None approval
    with pytest.raises(PermissionError):
        solve(req_drkhan, None)  # type: ignore

    # 2. Denied approval from authorize()
    req_ali = UserRequest(
        request_id="REQ-G2",
        user_id="Ali",
        role=Role.STUDENT,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
    )
    denied_approval = kb.authorize(req_ali)
    assert not denied_approval.approved
    with pytest.raises(PermissionError):
        solve(req_ali, denied_approval)

    # 3. Forged ApprovalResult(approved=True) NOT issued by KnowledgeBase.authorize()
    forged = ApprovalResult(
        approved=True,
        query="CanBook(DrKhan, Lab1)",
        explanation="Manually constructed bypass",
        user_id="DrKhan",
        resource_id="Lab1",
    )
    with pytest.raises(PermissionError) as exc_forge:
        solve(req_drkhan, forged)
    assert "not issued by KnowledgeBase.authorize()" in str(exc_forge.value)

    # 4. Authentic approval from Hina (SeminarSpace1) passed to DrKhan (Lab1) request
    req_hina = UserRequest(
        request_id="REQ-G3",
        user_id="Hina",
        role=Role.STAFF,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="SeminarSpace1",
        group_id="G5",
    )
    hina_approval = kb.authorize(req_hina)
    assert hina_approval.approved
    with pytest.raises(PermissionError) as exc_mismatch:
        solve(req_drkhan, hina_approval)
    assert "does not match" in str(exc_mismatch.value)


def test_all_heuristic_variants_return_valid_assignments():
    """Verify Plain, MRV+FC, and MRV+DH+LCV+FC all return valid constraint-satisfying schedules."""
    kb = KnowledgeBase()
    req = UserRequest(
        request_id="REQ-VARIANTS",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T2",
    )
    approval = kb.authorize(req)
    problem = CSPProblem(request=req)

    variants = [
        {"use_mrv": False, "use_fc": False, "use_dh": False, "use_lcv": False},
        {"use_mrv": True, "use_fc": True, "use_dh": False, "use_lcv": False},
        {"use_mrv": True, "use_fc": True, "use_dh": True, "use_lcv": True},
    ]
    for cfg in variants:
        res = solve(req, approval, problem=problem, **cfg)
        assert validate_assignment(res.full_assignment, problem) == []
        assert res.allocated_slot == "T2"
        assert res.full_assignment["G4"][0] == "T1"


def test_urgent_service_csp_single_variable_u1():
    """Verify Urgent_Service_Request uses single variable U1 and allocates matching support rooms."""
    from src.preprocessing.validator import validate_request

    kb = KnowledgeBase()
    cases = [
        ("medical", "MedicalSupport1", "medical_support", "Medical_Room_1", "Medical_Center"),
        ("security", "SecuritySupport1", "security_support", "Security_Desk_1", "Main_Gate"),
        ("facilities", "FacilitiesSupport1", "facilities_support", "Facilities_Desk_1", "Admin_Block"),
    ]
    for svc, exp_res, exp_type, exp_room, exp_loc in cases:
        req = validate_request({
            "user_id": "Ali",
            "role": "student",
            "request_type": "Urgent_Service_Request",
            "service_type": svc,
            "severity": 5,
            "time_sensitivity": 5,
            "crowd_level": 2,
            "origin": "Hostel",
        })
        assert req.resource_id == exp_res
        approval = kb.authorize(req)
        assert approval.approved
        assert approval.resource_id == exp_res

        alloc = solve(req, approval)
        assert alloc.requested_resource == exp_res
        assert alloc.resource_type == exp_type
        assert alloc.allocated_room == exp_room
        assert alloc.room_location == exp_loc
        assert list(alloc.full_assignment.keys()) == ["U1"]
        problem = CSPProblem(request=req)
        assert validate_assignment(alloc.full_assignment, problem) == []


def test_csp_demo_runs_cleanly(tmp_path):
    """Verify run_csp_demo runs all 5 demonstrations and writes output file."""
    out_file = tmp_path / "csp_demo.txt"
    text = run_csp_demo(output_path=out_file)
    assert out_file.exists()
    assert "DEMO (a)" in text
    assert "DEMO (b)" in text
    assert "DEMO (c)" in text
    assert "DEMO (d)" in text
    assert "DEMO (e)" in text
