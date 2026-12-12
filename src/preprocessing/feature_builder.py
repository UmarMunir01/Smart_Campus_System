"""Feature builder constructing 7-dimensional input vectors for ANN priority prediction.

Encodes inputs into fixed sequence [x1 Role, x2 RequestType, x3 Severity,
x4 TimeSensitivity, x5 CrowdLevel, x6 Distance, x7 EligibilityHint].
"""

import math
from typing import Any, Callable, Dict, Optional, Tuple

from src.common.enums import RequestType, Role
from src.common.models import FeatureVector, UserRequest
from src.preprocessing.validator import (
    SERVICE_TYPE_TO_RESOURCE,
    load_valid_graph_nodes,
    load_valid_resources,
)

ROLE_ENCODINGS = {
    Role.STUDENT: 0.0,
    Role.INSTRUCTOR: 0.5,
    Role.STAFF: 1.0,
}

REQUEST_TYPE_ENCODINGS = {
    RequestType.URGENT_SERVICE_REQUEST: 0.75,
    RequestType.FULL_SERVICE_REQUEST: 1.0,
}


def compute_euclidean_distance(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
    """Compute straight-line Euclidean distance between two 2D coordinates.

    Args:
        coord1: (x, y) tuple for first location.
        coord2: (x, y) tuple for second location.

    Returns:
        Euclidean straight-line distance as a float.
    """
    dx = float(coord1[0]) - float(coord2[0])
    dy = float(coord1[1]) - float(coord2[1])
    return math.sqrt(dx * dx + dy * dy)


def compute_max_pairwise_distance(nodes: Dict[str, Any]) -> float:
    """Calculate the maximum pairwise Euclidean distance between any two nodes on the campus map.

    Args:
        nodes: Dictionary mapping node names to dicts containing 'x' and 'y' coordinates.

    Returns:
        Maximum distance found across all node pairs, or 1.0 if insufficient nodes.
    """
    coords = [(info["x"], info["y"]) for info in nodes.values() if "x" in info and "y" in info]
    if len(coords) < 2:
        return 1.0

    max_dist = 0.0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dist = compute_euclidean_distance(coords[i], coords[j])
            if dist > max_dist:
                max_dist = dist
    return max_dist if max_dist > 0.0 else 1.0


def calculate_feature_distance(
    request: UserRequest,
    nodes: Dict[str, Any],
    resources: Dict[str, Any],
    max_campus_distance: float,
) -> float:
    """Compute normalized straight-line distance x6 without calling the Search module.

    Args:
        request: Validated UserRequest object.
        nodes: Campus graph landmark coordinate dictionary.
        resources: Catalog of campus resources and their home locations.
        max_campus_distance: Campus diameter for distance normalization.

    Returns:
        Normalized distance float in range [0.0, 1.0].
    """
    if not request.origin or request.origin not in nodes:
        return 0.0
    origin_coord = (nodes[request.origin]["x"], nodes[request.origin]["y"])

    target_coord: Optional[Tuple[float, float]] = None

    if request.request_type == RequestType.URGENT_SERVICE_REQUEST:
        res_id = request.resource_id
        if not res_id and request.service_type is not None:
            res_id = SERVICE_TYPE_TO_RESOURCE.get(request.service_type)
        if res_id and res_id in resources:
            home_loc = resources[res_id].get("home_location")
            if home_loc and home_loc in nodes:
                target_coord = (nodes[home_loc]["x"], nodes[home_loc]["y"])
    elif request.request_type == RequestType.FULL_SERVICE_REQUEST:
        # Full Service route destination is unknown until CSP allocates a room;
        # home_location provides the pre-allocation estimate for feature vector.
        if request.resource_id and request.resource_id in resources:
            home_loc = resources[request.resource_id].get("home_location")
            if home_loc and home_loc in nodes:
                target_coord = (nodes[home_loc]["x"], nodes[home_loc]["y"])

    if target_coord is None:
        return 0.0

    dist = compute_euclidean_distance(origin_coord, target_coord)
    norm_dist = dist / max_campus_distance if max_campus_distance > 0 else 0.0
    return min(max(norm_dist, 0.0), 1.0)


def build_feature_vector(
    request: UserRequest,
    graph_nodes: Optional[Dict[str, Any]] = None,
    resources_catalog: Optional[Dict[str, Any]] = None,
    eligibility_hint_fn: Optional[Callable[[UserRequest], int]] = None,
) -> Optional[FeatureVector]:
    """Construct the 7-dimensional feature vector [x1..x7] for ANN priority prediction.

    Args:
        request: Validated UserRequest instance.
        graph_nodes: Optional dictionary of campus graph landmarks.
        resources_catalog: Optional dictionary of campus resources.
        eligibility_hint_fn: Optional read-only lookup function returning 0 or 1.

    Returns:
        FeatureVector instance for Urgent and Full requests, or None for other request types.
    """
    if request.request_type not in (
        RequestType.URGENT_SERVICE_REQUEST,
        RequestType.FULL_SERVICE_REQUEST,
    ):
        return None

    if graph_nodes is None:
        graph_nodes = load_valid_graph_nodes()
    if resources_catalog is None:
        resources_catalog = load_valid_resources()

    max_dist = compute_max_pairwise_distance(graph_nodes)

    # x1: Role
    x1_role = ROLE_ENCODINGS.get(request.role, 0.0)

    # x2: RequestType
    x2_type = REQUEST_TYPE_ENCODINGS.get(request.request_type, 0.0)

    # x3: Severity (1..5 -> 0.0..1.0)
    sev = request.severity if request.severity is not None else 1
    x3_sev = (sev - 1) / 4.0

    # x4: Time Sensitivity (1..5 -> 0.0..1.0)
    ts = request.time_sensitivity if request.time_sensitivity is not None else 1
    x4_ts = (ts - 1) / 4.0

    # x5: Crowd Level (1..5 -> 0.0..1.0)
    crowd = request.crowd_level if request.crowd_level is not None else 1
    x5_crowd = (crowd - 1) / 4.0

    # x6: Distance
    x6_dist = calculate_feature_distance(
        request, graph_nodes, resources_catalog, max_dist
    )

    # x7: Eligibility Hint (read-only advisory hint)
    x7_hint = 0.0
    if eligibility_hint_fn is not None:
        try:
            x7_hint = float(eligibility_hint_fn(request))
        except Exception:
            x7_hint = 0.0

    return FeatureVector(
        role_code=x1_role,
        request_type_code=x2_type,
        severity_norm=x3_sev,
        time_sensitivity_norm=x4_ts,
        crowd_norm=x5_crowd,
        distance_norm=x6_dist,
        eligibility_hint=x7_hint,
    )
