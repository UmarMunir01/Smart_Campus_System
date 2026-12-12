"""Input normalization utilities for structured campus requests.

Cleans user inputs by trimming whitespace, resolving case-insensitivities,
mapping aliases to canonical enums, and standardizing location names.
"""

from typing import Any, Dict, Iterable, Optional

from src.common.enums import RequestType, Role, RouteMode, ServiceType

KNOWN_COURSE_IDS = ("AI", "ProgrammingFundamentals")


def clean_string(value: Optional[str]) -> Optional[str]:
    """Trim whitespace and return None if string is empty or None.

    Args:
        value: Raw string from input payload.

    Returns:
        Stripped string, or None if input was empty or None.
    """
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped if stripped else None


def _canonicalize_from_candidates(
    name: Optional[str],
    valid_candidates: Optional[Iterable[str]] = None,
    replace_separators: bool = False,
) -> Optional[str]:
    """Match a cleaned string case-insensitively against a catalog of canonical names.

    Args:
        name: Raw identifier string.
        valid_candidates: Optional collection of canonical identifier strings.
        replace_separators: When True, normalize spaces and hyphens to underscores.

    Returns:
        Matched canonical name, standardized string, or None if blank.
    """
    cleaned = clean_string(name)
    if not cleaned:
        return None

    standardized = cleaned.replace(" ", "_").replace("-", "_") if replace_separators else cleaned

    if valid_candidates:
        for candidate in valid_candidates:
            cand_low = candidate.lower()
            if cand_low == standardized.lower() or cand_low == cleaned.lower():
                return candidate

    return standardized


def canonicalize_location_name(
    name: Optional[str], valid_locations: Optional[Dict[str, Any]] = None
) -> Optional[str]:
    """Map a location string to its canonical campus graph node name.

    Args:
        name: Raw location string (e.g. 'main gate', 'MAIN_GATE', 'Main_Gate').
        valid_locations: Optional dictionary or set of recognized node names.

    Returns:
        Canonical location name matching campus graph node, or original trimmed name.
    """
    return _canonicalize_from_candidates(
        name, valid_candidates=valid_locations, replace_separators=True
    )


def canonicalize_catalog_name(
    name: Optional[str], valid_names: Optional[Iterable[str]] = None
) -> Optional[str]:
    """Map a resource or course identifier case-insensitively to its canonical catalog key.

    Args:
        name: Raw identifier string (e.g. 'lab1', 'ai').
        valid_names: Collection of canonical names from the catalog or knowledge base.

    Returns:
        Canonical identifier string if matched, otherwise cleaned input string.
    """
    return _canonicalize_from_candidates(
        name, valid_candidates=valid_names, replace_separators=False
    )


def normalize_request_payload(
    raw_data: Dict[str, Any],
    valid_locations: Optional[Dict[str, Any]] = None,
    valid_resources: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize fields of a raw request dictionary before schema validation.

    Args:
        raw_data: Raw input dictionary containing request fields.
        valid_locations: Optional dictionary of recognized campus graph nodes.
        valid_resources: Optional dictionary of recognized campus resources.

    Returns:
        Normalized dictionary with cleaned strings and canonical names.
    """
    normalized: Dict[str, Any] = {}

    for key, val in raw_data.items():
        if isinstance(val, str):
            normalized[key] = clean_string(val)
        else:
            normalized[key] = val

    # Normalize role if present
    if "role" in normalized and isinstance(normalized["role"], str):
        try:
            normalized["role"] = Role.from_string(normalized["role"]).value
        except ValueError:
            pass  # Validator will catch unrecognized roles

    # Normalize request_type if present
    if "request_type" in normalized and isinstance(normalized["request_type"], str):
        try:
            normalized["request_type"] = RequestType.from_string(
                normalized["request_type"]
            ).value
        except ValueError:
            pass  # Validator will catch unrecognized request types

    # Normalize route_mode if present
    if "route_mode" in normalized and isinstance(normalized["route_mode"], str):
        try:
            normalized["route_mode"] = RouteMode.from_string(
                normalized["route_mode"]
            ).value
        except ValueError:
            pass

    # Normalize service_type if present
    if "service_type" in normalized and isinstance(normalized["service_type"], str):
        try:
            normalized["service_type"] = ServiceType.from_string(
                normalized["service_type"]
            ).value
        except ValueError:
            pass

    # Standardize group_id to uppercase (e.g. 'g3' -> 'G3')
    if "group_id" in normalized and isinstance(normalized["group_id"], str):
        normalized["group_id"] = normalized["group_id"].strip().upper()

    # Standardize preferred_slot to uppercase (e.g. 't2' -> 'T2')
    if "preferred_slot" in normalized and isinstance(normalized["preferred_slot"], str):
        normalized["preferred_slot"] = normalized["preferred_slot"].strip().upper()

    # Canonicalize resource_id and known course_id case-insensitively
    if "resource_id" in normalized and isinstance(normalized["resource_id"], str):
        normalized["resource_id"] = canonicalize_catalog_name(
            normalized["resource_id"], valid_resources
        )

    if "course_id" in normalized and isinstance(normalized["course_id"], str):
        normalized["course_id"] = canonicalize_catalog_name(
            normalized["course_id"], KNOWN_COURSE_IDS
        )

    # Standardize locations
    if "origin" in normalized and isinstance(normalized["origin"], str):
        normalized["origin"] = canonicalize_location_name(
            normalized["origin"], valid_locations
        )

    if "destination" in normalized and isinstance(normalized["destination"], str):
        normalized["destination"] = canonicalize_location_name(
            normalized["destination"], valid_locations
        )

    return normalized
