"""CSP Backtracking Scheduler with switchable MRV ordering and Forward Checking.

CRITICAL NON-NEGOTIABLE RULE 4:
CSP runs ONLY when allocation is needed and NEVER before successful logical validation.
The solver strictly verifies that the passed ApprovalResult is approved, was produced by
KnowledgeBase.authorize(), and matches the current request's user_id and resource_id.
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.common.exceptions import NoSolutionError
from src.common.models import AllocationResult, ApprovalResult, UserRequest
from src.csp.constraints import is_consistent_step
from src.csp.problem import CSPProblem


class CSPSolver:
    """Backtracking solver supporting MRV variable ordering, Forward Checking, and execution trace."""

    def __init__(
        self,
        use_mrv: bool = True,
        use_fc: bool = True,
        use_dh: bool = False,
        use_lcv: bool = False,
    ) -> None:
        """Configure solver heuristics.

        Args:
            use_mrv: Whether to use Minimum Remaining Values (MRV) variable selection.
            use_fc: Whether to prune neighbor domains via Forward Checking (FC).
            use_dh: Whether to use Degree Heuristic (DH) as a tie-breaker for MRV.
            use_lcv: Whether to order domain values via Least Constraining Value (LCV).

        Returns:
            None.
        """
        self.use_mrv = use_mrv
        self.use_fc = use_fc
        self.use_dh = use_dh
        self.use_lcv = use_lcv
        self.nodes_explored = 0
        self.backtracks = 0
        self.trace: List[str] = []
        self.last_conflict: Optional[str] = None
        self.conflict_counts: Counter = Counter()

    def _record_conflict_category(self, reason: str) -> None:
        """Categorize and tally a conflict reason encountered during search.

        Args:
            reason: Conflict string returned by is_consistent_step.

        Returns:
            None.
        """
        if "Precedence conflict" in reason:
            self.conflict_counts["Precedence constraint (G4 < G3)"] += 1
        elif "Triangle 1" in reason:
            self.conflict_counts[
                "Triangle 1 slot constraint (G1, G2, G4 pairwise different)"
            ] += 1
        elif "Triangle 2" in reason:
            self.conflict_counts[
                "Triangle 2 slot constraint (G3, G5, G6 pairwise different)"
            ] += 1
        elif "Examiner clash" in reason:
            self.conflict_counts["Examiner clash (G1 != G3)"] += 1
        elif "Supervisor clash" in reason:
            self.conflict_counts["Supervisor clash (G2 != G5)"] += 1
        elif "Room exclusivity" in reason:
            self.conflict_counts["Physical room exclusivity"] += 1
        else:
            self.conflict_counts[reason] += 1

    def _unassigned_constraint_degree(
        self,
        var: str,
        assignment: Dict[str, Tuple[str, str]],
        problem: CSPProblem,
    ) -> int:
        """Count explicit diagram constraint edges linking var to currently unassigned neighbors.

        Args:
            var: Candidate variable name.
            assignment: Current partial variable assignment.
            problem: CSPProblem specification.

        Returns:
            Integer count of active constraints with unassigned variables.
        """
        degree = 0
        for v1, v2, _ in problem.inequality_constraints:
            if v1 == var and v2 not in assignment:
                degree += 1
            elif v2 == var and v1 not in assignment:
                degree += 1
        for earlier, later, _ in problem.precedence_constraints:
            if earlier == var and later not in assignment:
                degree += 1
            elif later == var and earlier not in assignment:
                degree += 1
        return degree

    def _select_unassigned_variable(
        self,
        assignment: Dict[str, Tuple[str, str]],
        domains: Dict[str, List[Tuple[str, str]]],
        problem: CSPProblem,
    ) -> str:
        """Select next unassigned variable using MRV (+ optional DH tie-breaker) or static order.

        Args:
            assignment: Current partial variable assignment.
            domains: Current candidate domains per variable.
            problem: CSPProblem specification.

        Returns:
            Selected unassigned variable name.
        """
        unassigned = [v for v in problem.variables if v not in assignment]
        if not self.use_mrv:
            return unassigned[0]

        if self.use_dh:
            # MRV with Degree Heuristic tie-breaker (highest unassigned constraint degree), then alphabetical
            return min(
                unassigned,
                key=lambda v: (
                    len(domains[v]),
                    -self._unassigned_constraint_degree(v, assignment, problem),
                    v,
                ),
            )

        # MRV: pick variable with fewest remaining domain values (tie-break alphabetically)
        return min(unassigned, key=lambda v: (len(domains[v]), v))

    def _order_domain_values(
        self,
        var: str,
        assignment: Dict[str, Tuple[str, str]],
        domains: Dict[str, List[Tuple[str, str]]],
        problem: CSPProblem,
    ) -> List[Tuple[str, str]]:
        """Order candidate domain values using Least Constraining Value (LCV) if enabled.

        Args:
            var: Variable being assigned.
            assignment: Current partial assignment.
            domains: Current candidate domains per variable.
            problem: CSPProblem specification.

        Returns:
            Ordered list of (slot_id, room_id) candidate tuples.
        """
        candidates = list(domains[var])
        if not self.use_lcv or len(candidates) <= 1:
            return candidates

        unassigned_neighbors = [
            nbr for nbr in sorted(problem.get_neighbors(var)) if nbr not in assignment
        ]

        scored: List[Tuple[int, int, Tuple[str, str]]] = []
        for idx, val in enumerate(candidates):
            assignment[var] = val
            ruled_out = 0
            for nbr in unassigned_neighbors:
                for nbr_val in domains[nbr]:
                    ok, _ = is_consistent_step(nbr, nbr_val, assignment, problem)
                    if not ok:
                        ruled_out += 1
            del assignment[var]
            scored.append((ruled_out, idx, val))

        scored.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in scored]

    def _forward_check(
        self,
        var: str,
        value: Tuple[str, str],
        assignment: Dict[str, Tuple[str, str]],
        domains: Dict[str, List[Tuple[str, str]]],
        problem: CSPProblem,
    ) -> Optional[Dict[str, List[Tuple[str, str]]]]:
        """Prune inconsistent values from unassigned neighbors' domains after assigning var = value.

        Args:
            var: Newly assigned variable.
            value: Assigned (slot_id, room_id) value.
            assignment: Current assignment including var = value.
            domains: Current domains dictionary.
            problem: CSPProblem definition.

        Returns:
            Updated pruned domains copy if all neighbors retain >= 1 value, or None on domain wipeout.
        """
        new_domains = {v: list(dom) for v, dom in domains.items()}
        new_domains[var] = [value]

        for neighbor in sorted(problem.get_neighbors(var)):
            if neighbor in assignment:
                continue

            surviving: List[Tuple[str, str]] = []
            elimination_reasons: List[str] = []

            for cand in new_domains[neighbor]:
                consistent, reason = is_consistent_step(
                    neighbor, cand, assignment, problem
                )
                if consistent:
                    surviving.append(cand)
                elif reason:
                    elimination_reasons.append(reason)

            if not surviving:
                for er in elimination_reasons:
                    self._record_conflict_category(er)
                sample_reason = (
                    elimination_reasons[0]
                    if elimination_reasons
                    else f"Domain wipeout on {neighbor}"
                )
                self.trace.append(
                    f"  [FC Wipeout] Assigning {var}={value} leaves 0 valid values for {neighbor} ({sample_reason})."
                )
                self.last_conflict = sample_reason
                return None

            new_domains[neighbor] = surviving

        return new_domains

    def _backtrack(
        self,
        assignment: Dict[str, Tuple[str, str]],
        domains: Dict[str, List[Tuple[str, str]]],
        problem: CSPProblem,
    ) -> Optional[Dict[str, Tuple[str, str]]]:
        """Recursive backtracking search over CSP variables and (slot, room) domains.

        Args:
            assignment: Current partial assignment.
            domains: Current variable domains.
            problem: CSPProblem definition.

        Returns:
            Complete valid assignment dict, or None if no solution exists in this branch.
        """
        if len(assignment) == len(problem.variables):
            return dict(assignment)

        var = self._select_unassigned_variable(assignment, domains, problem)
        ordered_values = self._order_domain_values(var, assignment, domains, problem)

        for value in ordered_values:
            self.nodes_explored += 1
            consistent, conflict_reason = is_consistent_step(
                var, value, assignment, problem
            )

            if not consistent:
                self.trace.append(
                    f"[Conflict] Try {var}={value} -> {conflict_reason}"
                )
                self.last_conflict = conflict_reason
                if conflict_reason:
                    self._record_conflict_category(conflict_reason)
                continue

            assignment[var] = value
            self.trace.append(f"[Assign] {var} = {value}")

            next_domains = domains
            if self.use_fc:
                pruned = self._forward_check(var, value, assignment, domains, problem)
                if pruned is None:
                    del assignment[var]
                    self.backtracks += 1
                    self.trace.append(
                        f"[Backtrack] Unassign {var}={value} due to Forward Checking wipeout."
                    )
                    continue
                next_domains = pruned

            result = self._backtrack(assignment, next_domains, problem)
            if result is not None:
                return result

            # Backtrack
            del assignment[var]
            self.backtracks += 1
            self.trace.append(f"[Backtrack] Unassign {var}={value}; trying next option.")

        return None

    def _diagnose_from_solver_state(
        self, problem: CSPProblem, domains: Dict[str, List[Tuple[str, str]]]
    ) -> Tuple[str, str]:
        """Derive NoSolutionError explanation strictly from actual solver search state and conflicts.

        Args:
            problem: Unsatisfiable CSPProblem.
            domains: Initial filtered domains.

        Returns:
            Tuple of (human_readable_explanation, blocking_constraint_name).
        """
        # 1. If initial unary domain filtering already left a variable empty
        for var in problem.variables:
            if not domains[var]:
                if problem.request_group == var and problem.preferred_slot:
                    block = f"Unary restriction on {var} ({problem.preferred_slot})"
                    msg = (
                        f"Exhausted search (nodes={self.nodes_explored}, backtracks={self.backtracks}): "
                        f"Group {var} has 0 valid domain values for preferred slot '{problem.preferred_slot}'."
                    )
                    return msg, block
                return (
                    f"Initial domain for group {var} is empty after unary filtering.",
                    f"Empty initial domain for {var}",
                )

        # 2. Report the most frequent conflict encountered during exhausted backtracking search
        if self.conflict_counts:
            top_constraint, count = self.conflict_counts.most_common(1)[0]
            msg = (
                f"Backtracking exhausted all branches (nodes_explored={self.nodes_explored}, "
                f"backtracks={self.backtracks}) with no valid assignment. "
                f"Most frequently triggered conflict (diagnostic; the proof of no solution is the exhausted backtracking search): "
                f"{top_constraint} (triggered {count} conflict/wipeout checks; last conflict: {self.last_conflict})."
            )
            return msg, top_constraint

        reason = self.last_conflict or "Joint constraints exhausted all domains"
        msg = (
            f"Backtracking exhausted all branches (nodes_explored={self.nodes_explored}, "
            f"backtracks={self.backtracks}). Diagnostic conflict: {reason}."
        )
        return msg, reason

    def solve_problem(self, problem: CSPProblem) -> Dict[str, Tuple[str, str]]:
        """Execute full backtracking search without shortcut pre-checks.

        Args:
            problem: Prepared CSPProblem instance.

        Returns:
            Valid complete assignment mapping variables to (slot_id, room_id).

        Raises:
            NoSolutionError: Raised strictly after search exhaustion / domain wipeout.
        """
        self.nodes_explored = 0
        self.backtracks = 0
        self.trace = []
        self.last_conflict = None
        self.conflict_counts = Counter()

        domains = problem.build_initial_domains()
        solution = self._backtrack({}, domains, problem)

        if solution is None:
            msg, block = self._diagnose_from_solver_state(problem, domains)
            raise NoSolutionError(msg, blocking_constraint=block)

        return solution


def verify_logic_approval(request: UserRequest, approval: ApprovalResult) -> None:
    """Strictly verify that approval came from KnowledgeBase.authorize(), is approved, and matches request.

    Args:
        request: UserRequest requiring scheduling.
        approval: ApprovalResult produced by KnowledgeBase.authorize().

    Returns:
        None.

    Raises:
        PermissionError: If approval is invalid, denied, forged, or mismatched.
    """
    if not isinstance(approval, ApprovalResult):
        raise PermissionError(
            "CSP Solver refused to run: Missing valid ApprovalResult object from Logic/KB."
        )
    if not getattr(approval, "_issued_by_authorize", False):
        raise PermissionError(
            "CSP Solver refused to run: ApprovalResult was not issued by KnowledgeBase.authorize()."
        )
    if not approval.approved:
        raise PermissionError(
            f"CSP Solver refused to run: Request was denied by Logic/KB ({approval.explanation})."
        )
    if approval.user_id != request.user_id:
        raise PermissionError(
            f"CSP Solver refused to run: Approval user '{approval.user_id}' does not match "
            f"request user '{request.user_id}'."
        )
    if approval.resource_id != request.resource_id:
        raise PermissionError(
            f"CSP Solver refused to run: Approval resource '{approval.resource_id}' does not match "
            f"request resource '{request.resource_id}'."
        )


def solve(
    request: UserRequest,
    approval: ApprovalResult,
    problem: Optional[CSPProblem] = None,
    use_mrv: bool = True,
    use_fc: bool = True,
    use_dh: bool = True,
    use_lcv: bool = True,
) -> AllocationResult:
    """Guarded CSP allocation entrypoint. Runs ONLY with authentic Logic approval.

    Args:
        request: Validated UserRequest needing resource allocation.
        approval: Authentic ApprovalResult issued by KnowledgeBase.authorize().
        problem: Optional pre-configured CSPProblem.
        use_mrv: Enable Minimum Remaining Values heuristic (default True).
        use_fc: Enable Forward Checking pruning (default True).
        use_dh: Enable Degree Heuristic tie-breaker for MRV (default True).
        use_lcv: Enable Least Constraining Value ordering (default True).

    Returns:
        AllocationResult with separated resource, type, slot, room, and room_location fields.

    Raises:
        PermissionError: If authorization guardrails fail.
        NoSolutionError: If constraints are unsatisfiable.
    """
    # Enforce mandatory authorization guardrails
    verify_logic_approval(request, approval)

    if problem is None:
        problem = CSPProblem(request=request)

    solver = CSPSolver(use_mrv=use_mrv, use_fc=use_fc, use_dh=use_dh, use_lcv=use_lcv)
    assignment = solver.solve_problem(problem)

    target_group = problem.request_group or request.group_id or "G3"
    if target_group not in assignment:
        raise NoSolutionError(
            f"Target group '{target_group}' was not present in CSP solution assignment.",
            blocking_constraint=f"Missing variable '{target_group}'",
        )
    allocated_slot, allocated_room = assignment[target_group]
    if allocated_room not in problem.rooms:
        raise NoSolutionError(
            f"Allocated room '{allocated_room}' does not exist in campus catalog.",
            blocking_constraint=f"Unknown room '{allocated_room}'",
        )
    room_location = problem.rooms[allocated_room]["location"]
    resource_type = problem.required_resource_types[target_group]

    target_label = (
        f"support request {target_group}"
        if target_group == "U1"
        else f"group {target_group}"
    )

    explanation = (
        f"Allocated resource '{request.resource_id}' ({resource_type}) for {target_label} "
        f"to room '{allocated_room}' (located at {room_location}) in time slot {allocated_slot}. "
        f"Solved via backtracking (MRV={use_mrv}, DH={use_dh}, LCV={use_lcv}, FC={use_fc}) "
        f"exploring {solver.nodes_explored} nodes with {solver.backtracks} backtracks."
    )

    return AllocationResult(
        requested_resource=request.resource_id or "Lab1",
        resource_type=resource_type,
        allocated_slot=allocated_slot,
        allocated_room=allocated_room,
        room_location=room_location,
        full_assignment=assignment,
        explanation=explanation,
        nodes_explored=solver.nodes_explored,
        backtracks=solver.backtracks,
    )
