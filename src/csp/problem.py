"""CSP scheduling problem definition, domain construction, and resource loader.

Loads variables G1..G6, diagram constraints, physical rooms, and time slots,
and constructs deterministic domain lists of (slot, room) pairs.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.common.enums import RequestType
from src.common.exceptions import ValidationError
from src.common.models import UserRequest


class CSPProblem:
    """Encapsulates variables, domains, and constraints for campus resource allocation."""

    def __init__(
        self,
        request: Optional[UserRequest] = None,
        csp_path: Optional[Path] = None,
        resources_path: Optional[Path] = None,
        allowed_slots_override: Optional[List[str]] = None,
    ) -> None:
        """Initialize the CSP problem instance from JSON definitions and optional request.

        Args:
            request: Optional validated UserRequest specifying target group, resource, and preferred slot.
            csp_path: Optional path to data/csp_problem.json.
            resources_path: Optional path to data/campus_resources.json.
            allowed_slots_override: Optional list of slot IDs to restrict global slot availability (e.g. for 2-slot failure demo).

        Returns:
            None.
        """
        project_root = Path(__file__).resolve().parent.parent.parent
        self.csp_path = csp_path or (project_root / "data" / "csp_problem.json")
        self.resources_path = resources_path or (
            project_root / "data" / "campus_resources.json"
        )

        try:
            with open(self.csp_path, "r", encoding="utf-8") as f:
                csp_data = json.load(f)
            with open(self.resources_path, "r", encoding="utf-8") as f:
                res_data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(
                f"Failed to load CSP configuration files: {exc}"
            ) from exc

        try:
            self.variables: List[str] = list(csp_data["variables"])
            self.default_resource_type: str = csp_data.get(
                "default_resource_type", "computer_lab"
            )

            # Load resources, rooms, and slots
            self.resources: Dict[str, Any] = res_data["resources"]
            self.rooms: Dict[str, Any] = res_data["rooms"]
            all_slots: Dict[str, Any] = res_data["slots"]
        except (KeyError, TypeError) as exc:
            raise ValidationError(
                f"Malformed CSP or resource catalog schema: missing {exc}"
            ) from exc

        if allowed_slots_override is not None:
            self.slots: Dict[str, Any] = {
                k: v for k, v in all_slots.items() if k in allowed_slots_override
            }
        else:
            self.slots = all_slots

        self.ordered_slots: List[str] = sorted(
            list(self.slots.keys()), key=lambda s: self.slots[s]["order"]
        )

        # Handle Urgent_Service_Request as single-variable CSP ("U1") over slots x matching support rooms
        if request is not None and request.request_type == RequestType.URGENT_SERVICE_REQUEST:
            self.variables = ["U1"]
            self.request_group = "U1"
            self.requested_resource = request.resource_id
            self.preferred_slot = request.preferred_slot

            res_type = self.default_resource_type
            if request.resource_id and request.resource_id in self.resources:
                res_type = self.resources[request.resource_id]["resource_type"]
            self.required_resource_types = {"U1": res_type}

            self.inequality_constraints = []
            self.precedence_constraints = []
            self.unary_unavailable_slots = csp_data.get("unary_unavailable_slots", {})
            self.room_exclusivity = bool(csp_data.get("room_exclusivity", True))
        else:
            # Map each variable to its required resource type
            self.required_resource_types = {
                var: self.default_resource_type for var in self.variables
            }

            self.request_group = None
            self.requested_resource = None
            self.preferred_slot = None

            if request is not None:
                self.request_group = request.group_id
                self.requested_resource = request.resource_id
                self.preferred_slot = request.preferred_slot
                if (
                    request.group_id
                    and request.group_id in self.required_resource_types
                    and request.resource_id
                    and request.resource_id in self.resources
                ):
                    self.required_resource_types[request.group_id] = self.resources[
                        request.resource_id
                    ]["resource_type"]

            # Load constraints
            self.inequality_constraints = [
                (c["var1"], c["var2"], c["label"])
                for c in csp_data.get("inequality_constraints", [])
            ]
            self.precedence_constraints = [
                (c["earlier"], c["later"], c["label"])
                for c in csp_data.get("precedence_constraints", [])
            ]
            self.unary_unavailable_slots = csp_data.get(
                "unary_unavailable_slots", {}
            )
            self.room_exclusivity = bool(csp_data.get("room_exclusivity", True))

    def get_slot_order(self, slot_id: str) -> int:
        """Return integer chronological order of a time slot (e.g. T1 -> 1).

        Args:
            slot_id: Time slot identifier.

        Returns:
            Integer order index.
        """
        return int(self.slots[slot_id]["order"])

    def build_initial_domains(self) -> Dict[str, List[Tuple[str, str]]]:
        """Build domain of valid (slot, room) pairs for each group variable applying unary filters.

        Args:
            None.

        Returns:
            Dictionary mapping each variable name to its list of valid (slot_id, room_id) tuples.
        """
        domains: Dict[str, List[Tuple[str, str]]] = {}

        for var in self.variables:
            req_type = self.required_resource_types[var]
            compatible_rooms = sorted(
                [
                    room_id
                    for room_id, meta in self.rooms.items()
                    if req_type in meta.get("supported_resource_types", [])
                ]
            )

            unavailable = set(self.unary_unavailable_slots.get(var, []))
            valid_slots = [s for s in self.ordered_slots if s not in unavailable]

            # Apply request's hard preferred_slot restriction if applicable
            if self.request_group == var and self.preferred_slot is not None:
                valid_slots = [s for s in valid_slots if s == self.preferred_slot]

            domains[var] = [
                (slot_id, room_id)
                for slot_id in valid_slots
                for room_id in compatible_rooms
            ]

        return domains

    def get_neighbors(self, var: str) -> Set[str]:
        """Return all variables constrained with the given variable.

        Args:
            var: Variable name (e.g. 'G3').

        Returns:
            Set of neighbor variable names.
        """
        neighbors: Set[str] = set()
        for v1, v2, _ in self.inequality_constraints:
            if v1 == var:
                neighbors.add(v2)
            elif v2 == var:
                neighbors.add(v1)

        for earlier, later, _ in self.precedence_constraints:
            if earlier == var:
                neighbors.add(later)
            elif later == var:
                neighbors.add(earlier)

        if self.room_exclusivity:
            for other in self.variables:
                if other != var:
                    neighbors.add(other)

        return neighbors
