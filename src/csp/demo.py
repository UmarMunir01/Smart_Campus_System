"""Phase 5 CSP Scheduler Demonstration Runner.

Demonstrates:
(a) Valid full assignment comparing plain backtracking vs MRV + Forward Checking.
(b) Hand-made conflicting assignment violating examiner clash, precedence, room exclusivity, and room-type incompatibility.
(c) Backtracking trace showing explicit conflict forcing backtracking.
(d) No solution with only 2 time slots available (triangle cliques G1-G2-G4 and G3-G5-G6 require 3 slots).
(e) No solution when G3's preferred slot is T1 (nothing precedes T1 for G4 < G3).
Saves complete output to docs/outputs/csp_demo.txt.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.enums import RequestType, Role
from src.common.exceptions import NoSolutionError, SmartCampusError
from src.common.models import UserRequest
from src.csp.constraints import validate_assignment
from src.csp.problem import CSPProblem
from src.csp.solver import CSPSolver, solve
from src.logic.knowledge_base import KnowledgeBase


def run_csp_demo(output_path: Optional[Path] = None) -> str:
    """Execute all five required CSP demonstrations and save formatted output.

    Args:
        output_path: Optional file path for csp_demo.txt.

    Returns:
        Formatted multi-section demonstration report string.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    if output_path is None:
        output_path = project_root / "docs" / "outputs" / "csp_demo.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kb = KnowledgeBase()
    lines: List[str] = []

    lines.append("=" * 78)
    lines.append("  SMART CAMPUS AI - CSP SCHEDULER DEMONSTRATIONS (Phase 5)")
    lines.append("=" * 78)
    lines.append("")

    # --- DEMO (a): Valid Full Assignment & Heuristic Comparison ---
    lines.append("-" * 78)
    lines.append(
        "DEMO (a): Valid Full Assignment (Plain Backtracking vs. MRV + FC vs. MRV + DH + LCV + FC)"
    )
    lines.append("-" * 78)

    req_s3a = UserRequest(
        request_id="REQ-DEMO-S3A",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T2",
    )
    approval_s3a = kb.authorize(req_s3a)

    # 1. Plain Backtracking (use_mrv=False, use_fc=False)
    res_plain = solve(
        req_s3a, approval_s3a, use_mrv=False, use_fc=False, use_dh=False, use_lcv=False
    )
    lines.append(
        f"1) Plain Backtracking (MRV=False, DH=False, LCV=False, FC=False):\n"
        f"   Nodes Explored: {res_plain.nodes_explored} | Backtracks: {res_plain.backtracks}"
    )

    # 2. MRV + Forward Checking (use_mrv=True, use_fc=True)
    res_mrv_fc = solve(
        req_s3a, approval_s3a, use_mrv=True, use_fc=True, use_dh=False, use_lcv=False
    )
    lines.append(
        f"2) MRV + Forward Checking (MRV=True, DH=False, LCV=False, FC=True):\n"
        f"   Nodes Explored: {res_mrv_fc.nodes_explored} | Backtracks: {res_mrv_fc.backtracks}"
    )

    # 3. MRV + DH + LCV + Forward Checking
    res_full_heur = solve(
        req_s3a, approval_s3a, use_mrv=True, use_fc=True, use_dh=True, use_lcv=True
    )
    lines.append(
        f"3) MRV + DH + LCV + Forward Checking (MRV=True, DH=True, LCV=True, FC=True):\n"
        f"   Nodes Explored: {res_full_heur.nodes_explored} | Backtracks: {res_full_heur.backtracks}"
    )
    lines.append("\nFull Valid Schedule Assignment (G1..G6):")
    for grp in sorted(res_mrv_fc.full_assignment.keys()):
        slot_id, room_id = res_mrv_fc.full_assignment[grp]
        lines.append(f"   {grp}: Slot={slot_id}, Room={room_id}")

    lines.append(
        f"\nRequested Resource Breakdown:\n"
        f"   requested_resource: {res_mrv_fc.requested_resource}\n"
        f"   resource_type:      {res_mrv_fc.resource_type}\n"
        f"   allocated_slot:     {res_mrv_fc.allocated_slot}\n"
        f"   allocated_room:     {res_mrv_fc.allocated_room}\n"
        f"   room_location:      {res_mrv_fc.room_location}"
    )
    lines.append("")

    # --- DEMO (b): Hand-Made Conflicting Assignment ---
    lines.append("-" * 78)
    lines.append("DEMO (b): Hand-Made Conflicting Assignment Validation")
    lines.append("-" * 78)
    prob_b = CSPProblem(request=req_s3a)
    bad_assignment: Dict[str, Tuple[str, str]] = {
        "G1": ("T3", "AI_Lab_Room_1"),
        "G2": ("T2", "AI_Lab_Room_1"),      # Also shares room with G3 in T2 -> room exclusivity violation!
        "G3": ("T3", "Seminar_Room_1"),     # Examiner clash with G1 (both T3), wrong room type (seminar_space for computer_lab), AND violates preferred_slot T2
        "G4": ("T4", "Science_Lab_1"),      # Violates G4 < G3 (T4 is NOT earlier than T3)
        "G5": ("T2", "AI_Lab_Room_1"),      # Shares (T2, AI_Lab_Room_1) with G2 -> room exclusivity! And G2 != G5 supervisor clash!
        "G6": ("T1", "AI_Lab_Room_2"),
    }
    violations = validate_assignment(bad_assignment, prob_b)
    lines.append(f"Detected {len(violations)} Constraint Violations:")
    for idx, v_msg in enumerate(violations, start=1):
        lines.append(f"   {idx}. {v_msg}")
    lines.append("")

    # --- DEMO (c): Conflict Forcing Backtracking Trace ---
    lines.append("-" * 78)
    lines.append("DEMO (c): Backtracking Trace Showing Explicit Conflicts and Backtracks")
    lines.append("-" * 78)
    # Run plain backtracking on S3c or S3a to clearly expose variable/domain conflict backtracking steps
    prob_c = CSPProblem(request=req_s3a)
    solver_trace = CSPSolver(use_mrv=False, use_fc=False)
    solver_trace.solve_problem(prob_c)
    lines.append(
        f"Plain Backtracking Trace (Total Nodes: {solver_trace.nodes_explored}, Backtracks: {solver_trace.backtracks}):"
    )
    for step_idx, trace_line in enumerate(solver_trace.trace[:30], start=1):
        lines.append(f"   [{step_idx:02d}] {trace_line}")
    if len(solver_trace.trace) > 30:
        lines.append(f"   ... ({len(solver_trace.trace) - 30} additional trace entries)")
    lines.append("")

    # --- DEMO (d): Unsatisfiable with Only 2 Slots Available ---
    lines.append("-" * 78)
    lines.append(
        "DEMO (d): Failure Case - Only Two Time Slots Available (T1, T2) "
        "(G1, G2, G4 pairwise different and G3, G5, G6 pairwise different)"
    )
    lines.append("-" * 78)
    prob_2slots = CSPProblem(allowed_slots_override=["T1", "T2"])
    solver_2slots = CSPSolver(use_mrv=True, use_fc=True)
    try:
        solver_2slots.solve_problem(prob_2slots)
        lines.append("UNEXPECTED: Found solution with 2 slots!")
    except NoSolutionError as exc:
        lines.append(f"Expected NoSolutionError Raised (after exhausted backtracking):")
        lines.append(
            f"   Nodes Explored: {solver_2slots.nodes_explored} | Backtracks: {solver_2slots.backtracks}"
        )
        lines.append(f"   Diagnostic Conflict: {exc.blocking_constraint}")
        lines.append(f"   Explanation:         {exc.message}")
    lines.append("")

    # --- DEMO (e): Unsatisfiable when G3 Preferred Slot is T1 ---
    lines.append("-" * 78)
    lines.append("DEMO (e): Failure Case - G3 Preferred Slot is T1 (Violates G4 < G3)")
    lines.append("-" * 78)
    req_s3e = UserRequest(
        request_id="REQ-DEMO-S3E",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T1",
    )
    approval_s3e = kb.authorize(req_s3e)
    from src.csp.solver import verify_logic_approval
    verify_logic_approval(req_s3e, approval_s3e)
    prob_s3e = CSPProblem(request=req_s3e)
    solver_s3e = CSPSolver(use_mrv=True, use_fc=True)
    try:
        solver_s3e.solve_problem(prob_s3e)
        lines.append("UNEXPECTED: Found solution for G3=T1!")
    except NoSolutionError as exc:
        lines.append(f"Expected NoSolutionError Raised (after exhausted backtracking):")
        lines.append(
            f"   Nodes Explored: {solver_s3e.nodes_explored} | Backtracks: {solver_s3e.backtracks}"
        )
        lines.append(f"   Diagnostic Conflict: {exc.blocking_constraint}")
        lines.append(f"   Explanation:         {exc.message}")
    lines.append("")

    # --- DEMO (f): Tighter 3-Slot Instance Comparison (Informational Only) ---
    lines.append("-" * 78)
    lines.append(
        "DEMO (f): Tighter 3-Slot Instance (T1, T2, T3) Heuristic Comparison (Informational)"
    )
    lines.append("-" * 78)
    prob_3slots = CSPProblem(
        request=req_s3a, allowed_slots_override=["T1", "T2", "T3"]
    )
    configs = [
        ("1) Plain Backtracking", False, False, False, False),
        ("2) MRV + Forward Checking", True, True, False, False),
        ("3) MRV + DH + LCV + Forward Checking", True, True, True, True),
    ]
    for label, mrv, fc, dh, lcv in configs:
        res_f = solve(
            req_s3a,
            approval_s3a,
            problem=prob_3slots,
            use_mrv=mrv,
            use_fc=fc,
            use_dh=dh,
            use_lcv=lcv,
        )
        lines.append(
            f"{label}: Nodes Explored = {res_f.nodes_explored} | Backtracks = {res_f.backtracks}"
        )

    lines.append("=" * 78)
    report = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    return report


CSP_HEURISTIC_MODES: List[Tuple[str, bool, bool, bool, bool]] = [
    ("Plain Backtracking", False, False, False, False),
    ("MRV + Forward Checking", True, True, False, False),
    ("MRV + DH + LCV + Forward Checking", True, True, True, True),
]


def solve_csp_demo_case(
    kb: KnowledgeBase,
    resource_id: str,
    group_id: str,
    preferred_slot: Optional[str] = None,
    use_mrv: bool = True,
    use_fc: bool = True,
    use_dh: bool = True,
    use_lcv: bool = True,
    compare_all: bool = False,
) -> Dict[str, Any]:
    """Solve a booking CSP schedule scenario and optionally compare the 3 heuristic modes.

    Args:
        kb: Initialized KnowledgeBase instance used for authentic authorization.
        resource_id: Target resource identifier ('Lab1' or 'SeminarSpace1').
        group_id: Target group identifier ('G1'..'G6').
        preferred_slot: Optional preferred time slot ('T1'..'T4' or None).
        use_mrv: Enable Minimum Remaining Values heuristic.
        use_fc: Enable Forward Checking pruning.
        use_dh: Enable Degree Heuristic tie-breaking.
        use_lcv: Enable Least Constraining Value ordering.
        compare_all: Whether to benchmark all 3 heuristic configurations.

    Returns:
        Dictionary with ok status, AllocationResult dictionary, heuristic comparison, or error.
    """
    user_id = "Hina" if resource_id == "SeminarSpace1" else "DrKhan"
    role = Role.STAFF if resource_id == "SeminarSpace1" else Role.INSTRUCTOR

    req = UserRequest(
        request_id="REQ-CSP-DEMO",
        user_id=user_id,
        role=role,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id=resource_id,
        group_id=group_id,
        preferred_slot=preferred_slot or None,
    )
    approval = kb.authorize(req)
    try:
        alloc = solve(
            req,
            approval,
            problem=CSPProblem(request=req),
            use_mrv=use_mrv,
            use_fc=use_fc,
            use_dh=use_dh,
            use_lcv=use_lcv,
        )
        comparison: List[Dict[str, Any]] = []
        if compare_all:
            for label, mrv, fc, dh, lcv in CSP_HEURISTIC_MODES:
                res_m = solve(
                    req,
                    approval,
                    problem=CSPProblem(request=req),
                    use_mrv=mrv,
                    use_fc=fc,
                    use_dh=dh,
                    use_lcv=lcv,
                )
                comparison.append(
                    {
                        "mode": label,
                        "nodes_explored": res_m.nodes_explored,
                        "backtracks": res_m.backtracks,
                        "allocated_slot": res_m.allocated_slot,
                        "allocated_room": res_m.allocated_room,
                    }
                )
        return {"ok": True, "allocation": alloc.to_dict(), "comparison": comparison}
    except (NoSolutionError, SmartCampusError, PermissionError) as exc:
        return {"ok": False, "error": str(exc), "comparison": []}


def build_csp_showcase_cases(kb: Optional[KnowledgeBase] = None) -> List[Dict[str, Any]]:
    """Build structured CSP stress-test and diagnostic showcase cards for the application UI.

    Args:
        kb: Optional pre-loaded KnowledgeBase instance.

    Returns:
        List of structured case dictionaries covering heuristics, conflict validation, and proofs.
    """
    active_kb = kb or KnowledgeBase()
    req_s3a = UserRequest(
        request_id="REQ-DEMO-S3A",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T2",
    )
    approval_s3a = active_kb.authorize(req_s3a)

    heur_runs: List[Dict[str, Any]] = []
    for label, mrv, fc, dh, lcv in CSP_HEURISTIC_MODES:
        res_h = solve(
            req_s3a, approval_s3a, use_mrv=mrv, use_fc=fc, use_dh=dh, use_lcv=lcv
        )
        heur_runs.append(
            {
                "mode": label,
                "nodes_explored": res_h.nodes_explored,
                "backtracks": res_h.backtracks,
                "slot": res_h.allocated_slot,
                "room": res_h.allocated_room,
            }
        )

    prob_b = CSPProblem(request=req_s3a)
    bad_assignment: Dict[str, Tuple[str, str]] = {
        "G1": ("T3", "AI_Lab_Room_1"),
        "G2": ("T2", "AI_Lab_Room_1"),
        "G3": ("T3", "Seminar_Room_1"),
        "G4": ("T4", "Science_Lab_1"),
        "G5": ("T2", "AI_Lab_Room_1"),
        "G6": ("T1", "AI_Lab_Room_2"),
    }
    violations = validate_assignment(bad_assignment, prob_b)

    prob_2slots = CSPProblem(allowed_slots_override=["T1", "T2"])
    solver_2slots = CSPSolver(use_mrv=True, use_fc=True)
    two_slot_reason = ""
    two_slot_constraint = ""
    try:
        solver_2slots.solve_problem(prob_2slots)
    except NoSolutionError as exc:
        two_slot_reason = exc.message
        two_slot_constraint = str(exc.blocking_constraint or "Clique / Slot Exclusivity")

    req_s3e = UserRequest(
        request_id="REQ-DEMO-S3E",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
        preferred_slot="T1",
    )
    prob_s3e = CSPProblem(request=req_s3e)
    solver_s3e = CSPSolver(use_mrv=True, use_fc=True)
    s3e_reason = ""
    s3e_constraint = ""
    try:
        solver_s3e.solve_problem(prob_s3e)
    except NoSolutionError as exc:
        s3e_reason = exc.message
        s3e_constraint = str(exc.blocking_constraint or "G4 < G3 Precedence")

    prob_3slots = CSPProblem(request=req_s3a, allowed_slots_override=["T1", "T2", "T3"])
    tight_runs: List[Dict[str, Any]] = []
    for label, mrv, fc, dh, lcv in CSP_HEURISTIC_MODES:
        res_t = solve(
            req_s3a,
            approval_s3a,
            problem=prob_3slots,
            use_mrv=mrv,
            use_fc=fc,
            use_dh=dh,
            use_lcv=lcv,
        )
        tight_runs.append(
            {
                "mode": label,
                "nodes_explored": res_t.nodes_explored,
                "backtracks": res_t.backtracks,
            }
        )

    return [
        {
            "id": "heuristics",
            "title": "4-Slot Optimal Timetable & Heuristic Speedup",
            "badge": "Satisfiable",
            "tone": "completed",
            "summary": "Compares Plain Backtracking against MRV + Forward Checking and Full Heuristics on DrKhan's G3 Lab1 booking.",
            "runs": heur_runs,
        },
        {
            "id": "tight_3slot",
            "title": "Tight 3-Slot Schedule Benchmark (T1, T2, T3)",
            "badge": "Stress Test",
            "tone": "completed",
            "summary": "Removes slot T4 so both 3-clique triangles (G1-G2-G4 and G3-G5-G6) saturate available slots.",
            "runs": tight_runs,
        },
        {
            "id": "conflict_audit",
            "title": "Constraint Violation Detector (Invalid Draft Audit)",
            "badge": f"{len(violations)} Violations Caught",
            "tone": "denied",
            "summary": "Audits an intentionally broken schedule against examiner clashes, G4 < G3 precedence, room exclusivity, and room capability.",
            "violations": violations,
        },
        {
            "id": "two_slot_proof",
            "title": "Unsatisfiable Proof: Only 2 Time Slots (T1, T2)",
            "badge": "Proven Unsolvable",
            "tone": "failed",
            "summary": two_slot_reason,
            "nodes_explored": solver_2slots.nodes_explored,
            "backtracks": solver_2slots.backtracks,
            "blocking_constraint": two_slot_constraint,
        },
        {
            "id": "precedence_proof",
            "title": "Unsatisfiable Proof: G3 Locked to T1 (Violates G4 < G3)",
            "badge": "Precedence Blocked",
            "tone": "failed",
            "summary": s3e_reason,
            "nodes_explored": solver_s3e.nodes_explored,
            "backtracks": solver_s3e.backtracks,
            "blocking_constraint": s3e_constraint,
        },
    ]
