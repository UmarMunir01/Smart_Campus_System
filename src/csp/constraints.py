"""Constraint verification and plain-English violation reporting for CSP scheduling.

Checks unary room-type compatibility, unavailability, preferred slots,
diagram inequalities, precedence (G4 < G3), and physical room exclusivity.
"""

from typing import Dict, List, Optional, Tuple

from src.csp.problem import CSPProblem


def check_unary_constraints(
    var: str, value: Tuple[str, str], problem: CSPProblem
) -> List[str]:
    """Check all unary constraints on a single variable assignment.

    Args:
        var: Variable name (e.g. 'G2').
        value: Assigned (slot_id, room_id) tuple.
        problem: CSPProblem instance defining rules and catalogs.

    Returns:
        List of plain-English violation strings (empty if valid).
    """
    violations: List[str] = []
    slot_id, room_id = value

    if slot_id not in problem.slots:
        violations.append(
            f"Unary violation on {var}: Time slot '{slot_id}' is not in available slots {problem.ordered_slots}."
        )
    if room_id not in problem.rooms:
        violations.append(
            f"Unary violation on {var}: Physical room '{room_id}' does not exist in campus catalog."
        )
        return violations

    # Room-type compatibility check
    req_type = problem.required_resource_types.get(var, problem.default_resource_type)
    supported = problem.rooms[room_id].get("supported_resource_types", [])
    if req_type not in supported:
        violations.append(
            f"Room compatibility violation on {var}: Room '{room_id}' supports {supported}, "
            f"which is incompatible with required resource type '{req_type}'."
        )

    # Demonstration unavailability unary constraint (e.g. G2 unavailable in T1)
    unavailable = problem.unary_unavailable_slots.get(var, [])
    if slot_id in unavailable:
        violations.append(
            f"Unary unavailability violation on {var}: {var} is marked unavailable in time slot {slot_id}."
        )

    # Preferred slot unary constraint from user request
    if problem.request_group == var and problem.preferred_slot is not None:
        if slot_id != problem.preferred_slot:
            violations.append(
                f"Preferred slot violation on {var}: Assigned {slot_id}, but request mandates {problem.preferred_slot}."
            )

    return violations


def is_consistent_step(
    var: str,
    value: Tuple[str, str],
    assignment: Dict[str, Tuple[str, str]],
    problem: CSPProblem,
) -> Tuple[bool, Optional[str]]:
    """Check if assigning var = value is consistent with unary rules and current partial assignment.

    Args:
        var: Variable being assigned.
        value: Candidate (slot_id, room_id) pair.
        assignment: Dictionary of currently assigned variables.
        problem: CSPProblem specification.

    Returns:
        Tuple of (is_consistent: bool, reason_if_conflict: Optional[str]).
    """
    unary_errs = check_unary_constraints(var, value, problem)
    if unary_errs:
        return False, unary_errs[0]

    slot, room = value

    # Check binary inequality constraints (different time slot)
    for v1, v2, label in problem.inequality_constraints:
        if v1 == var and v2 in assignment:
            if assignment[v2][0] == slot:
                return (
                    False,
                    f"Conflict on {var}={slot} with {v2}={assignment[v2][0]}: violates {v1} != {v2} ({label})",
                )
        elif v2 == var and v1 in assignment:
            if assignment[v1][0] == slot:
                return (
                    False,
                    f"Conflict on {var}={slot} with {v1}={assignment[v1][0]}: violates {v1} != {v2} ({label})",
                )

    # Check precedence constraints (earlier < later)
    slot_order = problem.get_slot_order(slot)
    for earlier, later, label in problem.precedence_constraints:
        if earlier == var and later in assignment:
            later_order = problem.get_slot_order(assignment[later][0])
            if not (slot_order < later_order):
                return (
                    False,
                    f"Precedence conflict: {earlier}={slot} is not strictly earlier than {later}={assignment[later][0]} ({label})",
                )
        elif later == var and earlier in assignment:
            earlier_order = problem.get_slot_order(assignment[earlier][0])
            if not (earlier_order < slot_order):
                return (
                    False,
                    f"Precedence conflict: {earlier}={assignment[earlier][0]} is not strictly earlier than {later}={slot} ({label})",
                )

    # Check room exclusivity (no two groups share the same physical room in the same slot)
    if problem.room_exclusivity:
        for other_var, other_val in assignment.items():
            if other_var != var and other_val == (slot, room):
                return (
                    False,
                    f"Room exclusivity conflict: {var} and {other_var} cannot both occupy {room} in slot {slot}",
                )

    return True, None


def validate_assignment(
    assignment: Dict[str, Tuple[str, str]],
    problem: CSPProblem,
    require_complete: bool = True,
) -> List[str]:
    """Audit a complete or partial schedule assignment and list every violated constraint in plain English.

    Args:
        assignment: Dictionary mapping group variables to (slot_id, room_id) pairs.
        problem: CSPProblem definition.
        require_complete: If True, flags unassigned variables as violations.

    Returns:
        List of human-readable strings describing each violated constraint (empty if completely valid).
    """
    violations: List[str] = []

    if require_complete:
        for var in problem.variables:
            if var not in assignment:
                violations.append(f"Incomplete schedule: Group '{var}' is unassigned.")

    # 1. Check unary constraints for every assigned variable
    for var in problem.variables:
        if var in assignment:
            violations.extend(check_unary_constraints(var, assignment[var], problem))

    # 2. Check diagram inequality constraints
    for v1, v2, label in problem.inequality_constraints:
        if v1 in assignment and v2 in assignment:
            s1 = assignment[v1][0]
            s2 = assignment[v2][0]
            if s1 == s2:
                violations.append(
                    f"{label} violated: {v1} and {v2} are both scheduled in time slot {s1} (must satisfy {v1} != {v2})."
                )

    # 3. Check precedence constraints (e.g. G4 < G3)
    for earlier, later, label in problem.precedence_constraints:
        if earlier in assignment and later in assignment:
            s_early = assignment[earlier][0]
            s_late = assignment[later][0]
            if s_early in problem.slots and s_late in problem.slots:
                if not (
                    problem.get_slot_order(s_early)
                    < problem.get_slot_order(s_late)
                ):
                    violations.append(
                        f"{label} violated: {earlier} ({s_early}) is NOT strictly earlier than {later} ({s_late})."
                    )

    # 4. Check physical room exclusivity across all pairs of variables
    if problem.room_exclusivity:
        vars_list = [v for v in problem.variables if v in assignment]
        for i in range(len(vars_list)):
            for j in range(i + 1, len(vars_list)):
                v1 = vars_list[i]
                v2 = vars_list[j]
                if assignment[v1] == assignment[v2]:
                    slot_id, room_id = assignment[v1]
                    violations.append(
                        f"Room exclusivity violated: {v1} and {v2} are both assigned to room '{room_id}' in slot {slot_id}."
                    )

    return violations
