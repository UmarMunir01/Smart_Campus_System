"""Data-driven pipeline definitions aligned with the master architecture diagram.

Defines which AI modules execute for each RequestType, including the conditional
'Route guidance needed?' branch on Booking_or_Scheduling requests.
"""

from typing import Dict, List

from src.common.enums import ModuleName, RequestType
from src.common.models import UserRequest

ALL_PIPELINE_MODULES: List[str] = [
    ModuleName.PREPROCESSING.value,
    ModuleName.ANN.value,
    ModuleName.LOGIC.value,
    ModuleName.CSP.value,
    ModuleName.SEARCH.value,
    ModuleName.RESPONSE.value,
]

# Base core AI module pipelines per request_type (between Preprocessing and Response)
PIPELINE_TABLE: Dict[RequestType, List[str]] = {
    RequestType.NAVIGATION_ONLY: [ModuleName.SEARCH.value],
    RequestType.ELIGIBILITY_CHECK: [ModuleName.LOGIC.value],
    RequestType.BOOKING_OR_SCHEDULING: [
        ModuleName.LOGIC.value,
        ModuleName.CSP.value,
    ],
    RequestType.URGENT_SERVICE_REQUEST: [
        ModuleName.ANN.value,
        ModuleName.LOGIC.value,
        ModuleName.CSP.value,
        ModuleName.SEARCH.value,
    ],
    RequestType.FULL_SERVICE_REQUEST: [
        ModuleName.ANN.value,
        ModuleName.LOGIC.value,
        ModuleName.CSP.value,
        ModuleName.SEARCH.value,
    ],
}


def requires_route_guidance(request: UserRequest) -> bool:
    """Evaluate the master diagram's 'Route guidance needed?' decision node.

    - Navigation_Only: Yes (core navigation request)
    - Eligibility_Check: No
    - Full_Service_Request: Yes (origin required)
    - Urgent_Service_Request: Yes (origin required)
    - Booking_or_Scheduling: Yes ONLY if route_guidance is True and origin is provided

    Args:
        request: Validated UserRequest instance.

    Returns:
        True if Search should run (provided upstream Logic/CSP succeed), False otherwise.
    """
    if request.request_type in (
        RequestType.NAVIGATION_ONLY,
        RequestType.FULL_SERVICE_REQUEST,
        RequestType.URGENT_SERVICE_REQUEST,
    ):
        return True
    if request.request_type == RequestType.BOOKING_OR_SCHEDULING:
        return bool(request.route_guidance and request.origin)
    return False


def get_planned_pipeline(request: UserRequest) -> List[str]:
    """Return the complete ordered module sequence planned for a validated request.

    Args:
        request: Validated UserRequest instance.

    Returns:
        Ordered list of module names starting with Preprocessing and ending with Response.
    """
    core_modules = list(PIPELINE_TABLE[request.request_type])

    if (
        request.request_type == RequestType.BOOKING_OR_SCHEDULING
        and requires_route_guidance(request)
        and ModuleName.SEARCH.value not in core_modules
    ):
        core_modules.append(ModuleName.SEARCH.value)

    return [ModuleName.PREPROCESSING.value] + core_modules + [ModuleName.RESPONSE.value]
