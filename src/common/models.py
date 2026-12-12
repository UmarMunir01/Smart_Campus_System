"""Data classes and result models for the Smart Campus AI System.

Every module returns structured, explainable result objects to ensure transparent
viva demonstration and clear decision traceability.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.common.enums import (
    PipelineStatus,
    PriorityLevel,
    RequestType,
    Role,
    RouteMode,
    ServiceType,
)


@dataclass
class UserRequest:
    """Normalized structured request submitted to the system."""

    request_id: str
    user_id: str
    role: Role
    request_type: RequestType
    origin: Optional[str] = None
    destination: Optional[str] = None
    route_mode: RouteMode = RouteMode.SHORTEST_DISTANCE
    course_id: Optional[str] = None
    resource_id: Optional[str] = None
    group_id: Optional[str] = None
    preferred_slot: Optional[str] = None
    severity: Optional[int] = None
    time_sensitivity: Optional[int] = None
    crowd_level: Optional[int] = None
    service_type: Optional[ServiceType] = None
    route_guidance: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert the user request to a dictionary representation.

        Args:
            None.

        Returns:
            Dictionary containing request fields with enum values as strings.
        """
        return {
            "request_id": self.request_id,
            "user_id": self.user_id,
            "role": self.role.value if self.role else None,
            "request_type": self.request_type.value if self.request_type else None,
            "origin": self.origin,
            "destination": self.destination,
            "route_mode": self.route_mode.value if self.route_mode else None,
            "course_id": self.course_id,
            "resource_id": self.resource_id,
            "group_id": self.group_id,
            "preferred_slot": self.preferred_slot,
            "severity": self.severity,
            "time_sensitivity": self.time_sensitivity,
            "crowd_level": self.crowd_level,
            "service_type": self.service_type.value if self.service_type else None,
            "route_guidance": self.route_guidance,
        }


@dataclass
class FeatureVector:
    """Seven-dimensional input feature vector for ANN classifiers in fixed order [x1..x7]."""

    role_code: float
    request_type_code: float
    severity_norm: float
    time_sensitivity_norm: float
    crowd_norm: float
    distance_norm: float
    eligibility_hint: float

    def to_list(self) -> List[float]:
        """Convert the feature vector into a 7-element float list in strict x1..x7 order.

        Args:
            None.

        Returns:
            List of 7 float feature values: [x1, x2, x3, x4, x5, x6, x7].
        """
        return [
            float(self.role_code),
            float(self.request_type_code),
            float(self.severity_norm),
            float(self.time_sensitivity_norm),
            float(self.crowd_norm),
            float(self.distance_norm),
            float(self.eligibility_hint),
        ]


@dataclass
class ApprovalResult:
    """Result of Logic/KB authorization check."""

    approved: bool
    query: str
    explanation: str
    proof_tree: Optional[Dict[str, Any]] = None
    missing_premise: Optional[str] = None
    applied_rules: List[str] = field(default_factory=list)
    user_id: Optional[str] = None
    resource_id: Optional[str] = None
    _issued_by_authorize: bool = field(default=False, init=False, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        """Convert approval result to dictionary.

        Args:
            None.

        Returns:
            Dictionary summarizing authorization outcome and proof.
        """
        return {
            "approved": self.approved,
            "query": self.query,
            "explanation": self.explanation,
            "missing_premise": self.missing_premise,
            "applied_rules": list(self.applied_rules),
            "proof_tree": self.proof_tree,
        }


@dataclass
class PriorityResult:
    """Result of ANN priority prediction."""

    priority_level: PriorityLevel
    probabilities: Dict[str, float]
    binary_urgent: int
    raw_score: float
    explanation: str
    is_informational: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert priority result to dictionary.

        Args:
            None.

        Returns:
            Dictionary with predicted class, probabilities, and informational note.
        """
        return {
            "priority_level": self.priority_level.value,
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "binary_urgent": self.binary_urgent,
            "raw_score": round(self.raw_score, 4),
            "explanation": self.explanation,
            "is_informational": self.is_informational,
        }


@dataclass
class AllocationResult:
    """Result of CSP room and time slot scheduling."""

    requested_resource: str
    resource_type: str
    allocated_slot: str
    allocated_room: str
    room_location: str
    full_assignment: Dict[str, Tuple[str, str]]
    explanation: str
    nodes_explored: int = 0
    backtracks: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert allocation result to dictionary.

        Args:
            None.

        Returns:
            Dictionary containing distinct fields for resource, room, slot, and location.
        """
        return {
            "requested_resource": self.requested_resource,
            "resource_type": self.resource_type,
            "allocated_slot": self.allocated_slot,
            "allocated_room": self.allocated_room,
            "room_location": self.room_location,
            "explanation": self.explanation,
            "nodes_explored": self.nodes_explored,
            "backtracks": self.backtracks,
            "full_schedule": {
                group: {"slot": val[0], "room": val[1]}
                for group, val in self.full_assignment.items()
            },
        }


@dataclass
class RouteResult:
    """Result of graph navigation search."""

    algorithm_used: str
    algorithm_reason: str
    path: List[str]
    edge_count: int
    total_cost: float
    expanded_nodes: List[str]
    expanded_count: int
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert route result to dictionary.

        Args:
            None.

        Returns:
            Dictionary containing path, cost metrics, algorithm, and expanded nodes.
        """
        return {
            "algorithm_used": self.algorithm_used,
            "algorithm_reason": self.algorithm_reason,
            "path": list(self.path),
            "edge_count": self.edge_count,
            "total_cost": round(self.total_cost, 2),
            "expanded_nodes": list(self.expanded_nodes),
            "expanded_count": self.expanded_count,
            "explanation": self.explanation,
        }


@dataclass
class FinalResponse:
    """Unified response object synthesized by the Final Response Layer."""

    request_id: str
    user_id: str
    role: str
    request_type: str
    status: PipelineStatus
    modules_executed: List[str]
    modules_skipped: List[str]
    priority: Optional[PriorityResult] = None
    authorization: Optional[ApprovalResult] = None
    allocation: Optional[AllocationResult] = None
    route: Optional[RouteResult] = None
    explanation: str = ""
    failed_at: Optional[str] = None
    failure_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert the final response to a structured dictionary.

        Args:
            None.

        Returns:
            Dictionary with only the sections for modules that actually ran.
        """
        data: Dict[str, Any] = {
            "request_id": self.request_id,
            "user_id": self.user_id,
            "role": self.role,
            "request_type": self.request_type,
            "status": self.status.value,
            "modules_executed": list(self.modules_executed),
            "modules_skipped": list(self.modules_skipped),
            "explanation": self.explanation,
        }
        if self.failed_at is not None:
            data["failed_at"] = self.failed_at
        if self.failure_reason is not None:
            data["failure_reason"] = self.failure_reason
        if self.priority is not None:
            data["priority"] = self.priority.to_dict()
        if self.authorization is not None:
            data["authorization"] = self.authorization.to_dict()
        if self.allocation is not None:
            data["allocation"] = self.allocation.to_dict()
        if self.route is not None:
            data["route"] = self.route.to_dict()
        return data
