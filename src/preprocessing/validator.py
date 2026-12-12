"""Input validation engine for structured campus requests.

Enforces schema contracts, required fields per request type, domain ranges,
catalog existence, and structural constraints (e.g. banning room fields).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from src.common.enums import RequestType, Role, RouteMode, ServiceType
from src.common.exceptions import UnknownLocationError, ValidationError
from src.common.models import UserRequest
from src.preprocessing.normalizer import normalize_request_payload

ALLOWED_ROLES = {r.value for r in Role}
ALLOWED_REQUEST_TYPES = {rt.value for rt in RequestType}
ALLOWED_GROUP_IDS = {"G1", "G2", "G3", "G4", "G5", "G6"}
ALLOWED_SLOTS = {"T1", "T2", "T3", "T4"}

STRING_FIELDS = (
    "request_id",
    "user_id",
    "role",
    "request_type",
    "origin",
    "destination",
    "route_mode",
    "course_id",
    "resource_id",
    "group_id",
    "preferred_slot",
    "service_type",
)

SERVICE_TYPE_TO_RESOURCE = {
    ServiceType.MEDICAL: "MedicalSupport1",
    ServiceType.SECURITY: "SecuritySupport1",
    ServiceType.FACILITIES: "FacilitiesSupport1",
}


def _load_json_section(
    file_path: Optional[Path], default_filename: str, section_key: str
) -> Dict[str, Any]:
    """Load a dictionary section from a data JSON file with safe error handling.

    Args:
        file_path: Optional override path to the JSON file.
        default_filename: Default filename inside data/ when file_path is None.
        section_key: Top-level JSON key to extract.

    Returns:
        Dictionary stored under section_key, or empty dict if file is absent.

    Raises:
        ValidationError: If the catalog file is unreadable or malformed JSON.
    """
    if file_path is None:
        file_path = (
            Path(__file__).resolve().parent.parent.parent / "data" / default_filename
        )
    if not file_path.exists():
        return {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(
            f"Failed to read catalog file '{file_path}': {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ValidationError(f"Catalog file '{file_path}' must contain a JSON object.")
    section = data.get(section_key, {})
    return section if isinstance(section, dict) else {}


def load_valid_graph_nodes(graph_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load campus graph nodes from data/campus_graph.json.

    Args:
        graph_path: Optional path to the graph JSON file.

    Returns:
        Dictionary mapping node names to their coordinate dictionaries.
    """
    return _load_json_section(graph_path, "campus_graph.json", "nodes")


def load_valid_resources(resources_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load recognized campus resources from data/campus_resources.json.

    Args:
        resources_path: Optional path to the resources JSON file.

    Returns:
        Dictionary of resource catalog definitions.
    """
    return _load_json_section(resources_path, "campus_resources.json", "resources")


def validate_required_fields(
    data: Dict[str, Any], required_fields: List[str], req_type: str
) -> None:
    """Ensure all mandatory fields for a specific request type are non-empty.

    Args:
        data: Request payload dictionary.
        required_fields: List of mandatory field names.
        req_type: Name of the request type for contextual error messages.

    Returns:
        None.

    Raises:
        ValidationError: If any required field is missing or None.
    """
    missing = [f for f in required_fields if data.get(f) is None]
    if missing:
        raise ValidationError(
            f"Request type '{req_type}' is missing required field(s): {', '.join(missing)}",
            details=f"Required for {req_type}: {required_fields}",
        )


def validate_integer_range(
    val: Any, field_name: str, min_val: int = 1, max_val: int = 5
) -> int:
    """Validate that a field is an integer within the specified range [min_val, max_val].

    Documented coercion rule:
    - Pure integer inputs (e.g. 3) within [min_val, max_val] are accepted.
    - String representations of integers (e.g. '3') are cleanly coerced to int.
    - Booleans (True, False), floats (3.5), non-integer strings ('3.5', 'high'),
      and None are rejected with ValidationError.

    Args:
        val: Input value to validate.
        field_name: Name of the field for error reporting.
        min_val: Minimum permitted integer value.
        max_val: Maximum permitted integer value.

    Returns:
        Validated integer.

    Raises:
        ValidationError: If value is not a valid integer or outside the range.
    """
    if val is None:
        raise ValidationError(
            f"Field '{field_name}' is required and cannot be None."
        )
    if isinstance(val, bool):
        raise ValidationError(
            f"Field '{field_name}' must be an integer between {min_val} and {max_val}, got boolean '{val}'"
        )
    if isinstance(val, float):
        raise ValidationError(
            f"Field '{field_name}' must be an integer between {min_val} and {max_val}, got float '{val}'"
        )
    try:
        num = int(val)
    except (TypeError, ValueError):
        raise ValidationError(
            f"Field '{field_name}' must be an integer between {min_val} and {max_val}, got '{val}'"
        )
    if num < min_val or num > max_val:
        raise ValidationError(
            f"Field '{field_name}' must be between {min_val} and {max_val}, got {num}"
        )
    return num


def validate_request(
    raw_payload: Dict[str, Any],
    graph_nodes: Optional[Dict[str, Any]] = None,
    resources_catalog: Optional[Dict[str, Any]] = None,
) -> UserRequest:
    """Validate and normalize a user request into a strongly typed UserRequest object.

    Args:
        raw_payload: Unprocessed dictionary submitted by the user.
        graph_nodes: Optional dictionary of recognized campus landmarks.
        resources_catalog: Optional dictionary of recognized campus resources.

    Returns:
        Validated UserRequest dataclass instance.

    Raises:
        ValidationError: If schema, types, forbidden fields, or values are invalid.
        UnknownLocationError: If referenced campus locations are not in the graph.
    """
    if not isinstance(raw_payload, dict):
        raise ValidationError("Request payload must be a JSON object dictionary.")

    # Validate string-typed fields before normalization
    for str_field in STRING_FIELDS:
        if str_field in raw_payload and raw_payload[str_field] is not None:
            if not isinstance(raw_payload[str_field], str):
                raise ValidationError(
                    f"Field '{str_field}' must be a string, got {type(raw_payload[str_field]).__name__}."
                )

    # 1. Reject forbidden 'room' field
    if "room" in raw_payload and raw_payload["room"] is not None:
        raise ValidationError(
            "Field 'room' is strictly forbidden in user requests; rooms are allocated exclusively by CSP.",
            details="Remove the 'room' field and specify 'resource_id' instead.",
        )

    # Load lookup catalogs if not passed
    if graph_nodes is None:
        graph_nodes = load_valid_graph_nodes()
    if resources_catalog is None:
        resources_catalog = load_valid_resources()

    # 2. Normalize payload strings, aliases, and locations
    data = normalize_request_payload(
        raw_payload, valid_locations=graph_nodes, valid_resources=resources_catalog
    )

    # 3. Validate user_id
    user_id = data.get("user_id")
    if not user_id:
        raise ValidationError("Field 'user_id' is mandatory and cannot be empty.")

    # 4. Validate role
    role_str = data.get("role")
    if not role_str:
        raise ValidationError("Field 'role' is mandatory and cannot be empty.")
    if role_str not in ALLOWED_ROLES:
        raise ValidationError(
            f"Role '{role_str}' is invalid. Allowed roles: {sorted(list(ALLOWED_ROLES))}"
        )
    role_enum = Role(role_str)

    # 5. Validate request_type
    req_type_str = data.get("request_type")
    if not req_type_str:
        raise ValidationError("Field 'request_type' is mandatory and cannot be empty.")
    if req_type_str not in ALLOWED_REQUEST_TYPES:
        raise ValidationError(
            f"Unknown request_type: '{req_type_str}'. Allowed: {sorted(list(ALLOWED_REQUEST_TYPES))}"
        )
    req_type_enum = RequestType(req_type_str)

    # 6. Reject destination field for non-navigation request types
    if req_type_enum != RequestType.NAVIGATION_ONLY and data.get("destination") is not None:
        if req_type_enum in (
            RequestType.FULL_SERVICE_REQUEST,
            RequestType.URGENT_SERVICE_REQUEST,
        ):
            raise ValidationError(
                f"Field 'destination' is not allowed in {req_type_enum.value}; the navigation target is determined dynamically by CSP room allocation."
            )
        raise ValidationError(
            f"Field 'destination' is not allowed in {req_type_enum.value}; only Navigation_Only accepts an explicit destination."
        )

    # 7. Check required fields per request type
    if req_type_enum == RequestType.NAVIGATION_ONLY:
        validate_required_fields(
            data, ["user_id", "role", "origin", "destination"], req_type_str
        )
    elif req_type_enum == RequestType.ELIGIBILITY_CHECK:
        validate_required_fields(data, ["user_id", "role", "course_id"], req_type_str)
    elif req_type_enum == RequestType.BOOKING_OR_SCHEDULING:
        validate_required_fields(
            data, ["user_id", "role", "resource_id", "group_id"], req_type_str
        )
    elif req_type_enum == RequestType.URGENT_SERVICE_REQUEST:
        validate_required_fields(
            data,
            [
                "user_id",
                "role",
                "service_type",
                "severity",
                "time_sensitivity",
                "crowd_level",
                "origin",
            ],
            req_type_str,
        )
    elif req_type_enum == RequestType.FULL_SERVICE_REQUEST:
        validate_required_fields(
            data,
            [
                "user_id",
                "role",
                "resource_id",
                "group_id",
                "severity",
                "time_sensitivity",
                "crowd_level",
                "origin",
            ],
            req_type_str,
        )

    # Validate optional route_guidance flag
    raw_rg = data.get("route_guidance")
    if raw_rg is not None:
        if not isinstance(raw_rg, bool):
            raise ValidationError(
                f"Field 'route_guidance' must be a boolean (true/false), got '{raw_rg}'."
            )
        route_guidance_bool = raw_rg
    else:
        route_guidance_bool = False

    if (
        req_type_enum == RequestType.BOOKING_OR_SCHEDULING
        and route_guidance_bool
        and data.get("origin") is None
    ):
        raise ValidationError(
            "Booking_or_Scheduling with 'route_guidance: true' requires an 'origin' location."
        )

    # 8. Validate locations against campus graph
    origin = data.get("origin")
    if origin is not None:
        if graph_nodes and origin not in graph_nodes:
            raise UnknownLocationError(
                origin, details=f"Valid locations: {sorted(list(graph_nodes.keys()))}"
            )

    destination = data.get("destination")
    if destination is not None:
        if graph_nodes and destination not in graph_nodes:
            raise UnknownLocationError(
                destination,
                details=f"Valid locations: {sorted(list(graph_nodes.keys()))}",
            )

    # 9. Validate resource_id
    resource_id = data.get("resource_id")
    if resource_id is not None:
        if resources_catalog and resource_id not in resources_catalog:
            raise ValidationError(
                f"Unknown resource_id: '{resource_id}'. Recognized resources: {sorted(list(resources_catalog.keys()))}"
            )

    # 10. Validate group_id
    group_id = data.get("group_id")
    if group_id is not None:
        if group_id not in ALLOWED_GROUP_IDS:
            raise ValidationError(
                f"Invalid group_id: '{group_id}'. Allowed groups: {sorted(list(ALLOWED_GROUP_IDS))}"
            )

    # 11. Validate preferred_slot
    preferred_slot = data.get("preferred_slot")
    if preferred_slot is not None:
        if preferred_slot not in ALLOWED_SLOTS:
            raise ValidationError(
                f"Invalid preferred_slot: '{preferred_slot}'. Allowed slots: {sorted(list(ALLOWED_SLOTS))}"
            )

    # 12. Validate route_mode
    route_mode_val = data.get("route_mode")
    if route_mode_val is not None:
        try:
            route_mode_enum = RouteMode(route_mode_val)
        except ValueError:
            raise ValidationError(f"Invalid route_mode: '{route_mode_val}'")
    else:
        route_mode_enum = RouteMode.SHORTEST_DISTANCE

    # 13. Validate service_type and derive resource_id for Urgent_Service_Request
    service_type_val = data.get("service_type")
    service_type_enum: Optional[ServiceType] = None
    if service_type_val is not None:
        try:
            service_type_enum = ServiceType(service_type_val)
        except ValueError:
            raise ValidationError(f"Invalid service_type: '{service_type_val}'")

    if req_type_enum == RequestType.URGENT_SERVICE_REQUEST and service_type_enum is not None:
        resource_id = SERVICE_TYPE_TO_RESOURCE[service_type_enum]

    # 14. Validate numeric ratings (1 to 5)
    severity_int = (
        validate_integer_range(data["severity"], "severity")
        if data.get("severity") is not None
        else None
    )
    time_sensitivity_int = (
        validate_integer_range(data["time_sensitivity"], "time_sensitivity")
        if data.get("time_sensitivity") is not None
        else None
    )
    crowd_level_int = (
        validate_integer_range(data["crowd_level"], "crowd_level")
        if data.get("crowd_level") is not None
        else None
    )

    # 15. Auto-generate request_id if missing
    request_id = data.get("request_id")
    if not request_id:
        request_id = f"REQ-{uuid.uuid4().hex[:8].upper()}"

    return UserRequest(
        request_id=request_id,
        user_id=str(user_id),
        role=role_enum,
        request_type=req_type_enum,
        origin=origin,
        destination=destination,
        route_mode=route_mode_enum,
        course_id=data.get("course_id"),
        resource_id=resource_id,
        group_id=group_id,
        preferred_slot=preferred_slot,
        severity=severity_int,
        time_sensitivity=time_sensitivity_int,
        crowd_level=crowd_level_int,
        service_type=service_type_enum,
        route_guidance=route_guidance_bool,
    )
