"""Final Response Layer synthesizing outputs exclusively from modules that actually executed.

Enforces Non-Negotiable Rule 6: skipped modules never appear in output sections.
Provides both structured FinalResponse dictionaries and human-readable explanations.
"""

from typing import Any, Dict, List, Optional

from src.common.enums import PipelineStatus
from src.common.models import (
    AllocationResult,
    ApprovalResult,
    FinalResponse,
    PriorityResult,
    RouteResult,
    UserRequest,
)


def build_final_response(
    request: Optional[UserRequest],
    raw_metadata: Dict[str, Any],
    status: PipelineStatus,
    modules_executed: List[str],
    modules_skipped: List[str],
    priority: Optional[PriorityResult] = None,
    authorization: Optional[ApprovalResult] = None,
    allocation: Optional[AllocationResult] = None,
    route: Optional[RouteResult] = None,
    failed_at: Optional[str] = None,
    failure_reason: Optional[str] = None,
    explanation: str = "",
) -> FinalResponse:
    """Construct an execution-truthful FinalResponse containing only sections from executed modules.

    Args:
        request: Validated UserRequest (or None if Preprocessing failed).
        raw_metadata: Fallback request identifiers when request is None.
        status: Final pipeline outcome (completed, denied, failed, invalid).
        modules_executed: Ordered list of modules that ran.
        modules_skipped: List of modules that did not execute.
        priority: Optional PriorityResult (included ONLY if ANN ran).
        authorization: Optional ApprovalResult (included ONLY if Logic ran).
        allocation: Optional AllocationResult (included ONLY if CSP ran).
        route: Optional RouteResult (included ONLY if Search ran).
        failed_at: Optional module name where pipeline halted.
        failure_reason: Optional explanation of error or denial.
        explanation: Overall summary explanation string.

    Returns:
        Structured FinalResponse dataclass instance.
    """
    req_id = request.request_id if request else str(raw_metadata.get("request_id", "REQ-UNKNOWN"))
    user_id = request.user_id if request else str(raw_metadata.get("user_id", "Unknown"))
    role_str = request.role.value if request else str(raw_metadata.get("role", "Unknown"))
    req_type_str = (
        request.request_type.value
        if request
        else str(raw_metadata.get("request_type", "Unknown"))
    )

    if not explanation:
        parts: List[str] = []
        if status == PipelineStatus.COMPLETED:
            if authorization is not None:
                parts.append(authorization.explanation)
            if allocation is not None:
                parts.append(allocation.explanation)
            if route is not None:
                parts.append(route.explanation)
            if not parts:
                parts.append("Request completed successfully.")
        elif status == PipelineStatus.DENIED:
            raw_reason = failure_reason or (authorization.explanation if authorization else "")
            core_reason = raw_reason.splitlines()[0] if raw_reason else ""
            parts.append(f"Request denied by Logic/KB: {core_reason}")
        elif status == PipelineStatus.FAILED:
            parts.append(f"Request failed at {failed_at}: {failure_reason}")
        elif status == PipelineStatus.INVALID:
            parts.append(f"Invalid request rejected at Preprocessing: {failure_reason}")
        explanation = " ".join(parts)

    return FinalResponse(
        request_id=req_id,
        user_id=user_id,
        role=role_str,
        request_type=req_type_str,
        status=status,
        modules_executed=list(modules_executed),
        modules_skipped=list(modules_skipped),
        priority=priority if "ANN" in modules_executed else None,
        authorization=authorization if "Logic" in modules_executed else None,
        allocation=allocation if "CSP" in modules_executed else None,
        route=route if "Search" in modules_executed else None,
        explanation=explanation,
        failed_at=failed_at,
        failure_reason=failure_reason,
    )


def format_final_response(response: FinalResponse) -> str:
    """Format a FinalResponse object into a clean human-readable multi-section report.

    Displays ONLY the sections corresponding to modules in response.modules_executed.

    Args:
        response: FinalResponse dataclass instance.

    Returns:
        Formatted multi-line string for CLI/UI display.
    """
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append(f"  SMART CAMPUS AI - FINAL RESPONSE ({response.request_id})")
    lines.append("=" * 78)
    lines.append(f"User ID:          {response.user_id} (Role: {response.role})")
    lines.append(f"Request Type:     {response.request_type}")
    lines.append(f"Final Status:     {response.status.value.upper()}")
    lines.append(f"Modules Executed: {', '.join(response.modules_executed)}")
    lines.append(
        f"Modules Skipped:  {', '.join(response.modules_skipped) if response.modules_skipped else 'None'}"
    )

    if response.failed_at or response.failure_reason:
        lines.append("")
        lines.append("[FAILURE / REJECTION DETAILS]")
        if response.failed_at:
            lines.append(f"  Failed At:      {response.failed_at}")
        if response.failure_reason:
            core_failure = response.failure_reason.splitlines()[0]
            lines.append(f"  Reason:         {core_failure}")

    # ANN Section (ONLY if ANN ran)
    if response.priority is not None:
        priority = response.priority
        lines.append("")
        label = (
            "PRIORITY PREDICTION (Informational - Did NOT Influence Decision)"
            if priority.is_informational
            else "PRIORITY PREDICTION (ANN Operational Model)"
        )
        lines.append(f"[{label}]")
        lines.append(f"  Predicted Level: {priority.priority_level.value}")
        lines.append(
            f"  Perceptron baseline (not used for decisions): Binary Urgent = {priority.binary_urgent}"
        )
        lines.append(f"  Probabilities:   {priority.probabilities}")
        lines.append(f"  Note:            {priority.explanation}")

    # Logic/KB Section (ONLY if Logic ran)
    if response.authorization is not None:
        auth = response.authorization
        lines.append("")
        lines.append("[LOGIC / KNOWLEDGE BASE AUTHORIZATION & PROOF]")
        lines.append(f"  Query Evaluated: {auth.query}")
        lines.append(f"  Allowed / True:  {auth.approved}")
        if auth.applied_rules:
            lines.append(f"  Rules Applied:   {', '.join(auth.applied_rules)}")
        exp_lines = auth.explanation.splitlines()
        lines.append(f"  Proof / Reason:  {exp_lines[0] if exp_lines else ''}")
        for extra_line in exp_lines[1:]:
            lines.append(f"                   {extra_line}")

    # CSP Section (ONLY if CSP ran)
    if response.allocation is not None:
        allocation = response.allocation
        lines.append("")
        lines.append("[CSP RESOURCE & ROOM ALLOCATION]")
        lines.append(f"  Requested Resource: {allocation.requested_resource}")
        lines.append(f"  Resource Type:      {allocation.resource_type}")
        lines.append(f"  Allocated Slot:     {allocation.allocated_slot}")
        lines.append(f"  Allocated Room:     {allocation.allocated_room}")
        lines.append(f"  Room Location:      {allocation.room_location}")
        lines.append(
            f"  Solver Stats:       {allocation.nodes_explored} nodes explored, {allocation.backtracks} backtracks"
        )

    # Search Section (ONLY if Search ran)
    if response.route is not None:
        route = response.route
        lines.append("")
        lines.append("[SEARCH & CAMPUS NAVIGATION ROUTE]")
        lines.append(f"  Algorithm Used:  {route.algorithm_used}")
        lines.append(f"  Policy Reason:   {route.algorithm_reason}")
        lines.append(f"  Optimal Path:    {' -> '.join(route.path)}")
        lines.append(
            f"  Edges / Cost:    {route.edge_count} edge(s) | Weighted Cost = {route.total_cost:.1f}"
        )
        lines.append(f"  Expanded ({route.expanded_count:2d}):   {route.expanded_nodes}")

    lines.append("")
    lines.append("[OVERALL EXPLANATION]")
    lines.append(f"  {response.explanation}")
    lines.append("=" * 78)

    return "\n".join(lines)
