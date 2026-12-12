"""Enumerations for roles, request types, routing modes, priorities, and statuses."""

from enum import Enum


class Role(str, Enum):
    """User roles recognized by the system."""

    STUDENT = "student"
    INSTRUCTOR = "instructor"
    STAFF = "staff"

    @classmethod
    def from_string(cls, value: str) -> "Role":
        """Convert a string to a Role enum member case-insensitively.

        Args:
            value: Raw role string from user input.

        Returns:
            Matching Role enum member.
        """
        cleaned = value.strip().lower()
        for member in cls:
            if member.value == cleaned:
                return member
        raise ValueError(f"Unknown role: '{value}'. Allowed: {[r.value for r in cls]}")


class RequestType(str, Enum):
    """Supported pipeline request types."""

    NAVIGATION_ONLY = "Navigation_Only"
    ELIGIBILITY_CHECK = "Eligibility_Check"
    BOOKING_OR_SCHEDULING = "Booking_or_Scheduling"
    URGENT_SERVICE_REQUEST = "Urgent_Service_Request"
    FULL_SERVICE_REQUEST = "Full_Service_Request"

    @classmethod
    def from_string(cls, value: str) -> "RequestType":
        """Normalize and parse a request type string with common aliases.

        Args:
            value: Raw request type string.

        Returns:
            Normalized RequestType enum member.
        """
        cleaned = value.strip().replace(" ", "_").replace("-", "_").lower()
        aliases = {
            "navigation_only": cls.NAVIGATION_ONLY,
            "navigation": cls.NAVIGATION_ONLY,
            "route": cls.NAVIGATION_ONLY,
            "eligibility_check": cls.ELIGIBILITY_CHECK,
            "eligibility": cls.ELIGIBILITY_CHECK,
            "booking_or_scheduling": cls.BOOKING_OR_SCHEDULING,
            "booking": cls.BOOKING_OR_SCHEDULING,
            "scheduling": cls.BOOKING_OR_SCHEDULING,
            "urgent_service_request": cls.URGENT_SERVICE_REQUEST,
            "urgent_service": cls.URGENT_SERVICE_REQUEST,
            "urgent": cls.URGENT_SERVICE_REQUEST,
            "full_service_request": cls.FULL_SERVICE_REQUEST,
            "full_service": cls.FULL_SERVICE_REQUEST,
            "full": cls.FULL_SERVICE_REQUEST,
        }
        if cleaned in aliases:
            return aliases[cleaned]
        raise ValueError(
            f"Unknown request type: '{value}'. Allowed: {[r.value for r in cls]}"
        )


class RouteMode(str, Enum):
    """Search policy modes for campus navigation."""

    FEWEST_STOPS = "fewest_stops"
    SHORTEST_DISTANCE = "shortest_distance"

    @classmethod
    def from_string(cls, value: str) -> "RouteMode":
        """Convert a string to a RouteMode enum member.

        Args:
            value: Raw route mode string.

        Returns:
            Matching RouteMode enum member.
        """
        cleaned = value.strip().replace(" ", "_").replace("-", "_").lower()
        aliases = {
            "fewest_stops": cls.FEWEST_STOPS,
            "fewest_hops": cls.FEWEST_STOPS,
            "bfs": cls.FEWEST_STOPS,
            "shortest_distance": cls.SHORTEST_DISTANCE,
            "shortest_path": cls.SHORTEST_DISTANCE,
            "cheapest": cls.SHORTEST_DISTANCE,
            "astar": cls.SHORTEST_DISTANCE,
        }
        if cleaned in aliases:
            return aliases[cleaned]
        raise ValueError(
            f"Unknown route mode: '{value}'. Allowed: {[m.value for m in cls]}"
        )


class PriorityLevel(str, Enum):
    """ANN multiclass priority classifications."""

    URGENT = "Urgent"
    HIGH = "High"
    NORMAL = "Normal"
    LOW = "Low"


class ServiceType(str, Enum):
    """Urgent service categories."""

    MEDICAL = "medical"
    SECURITY = "security"
    FACILITIES = "facilities"

    @classmethod
    def from_string(cls, value: str) -> "ServiceType":
        """Convert a string to a ServiceType enum member.

        Args:
            value: Raw service type string.

        Returns:
            Matching ServiceType enum member.
        """
        cleaned = value.strip().lower()
        for member in cls:
            if member.value == cleaned:
                return member
        raise ValueError(
            f"Unknown service type: '{value}'. Allowed: {[s.value for s in cls]}"
        )


class PipelineStatus(str, Enum):
    """Overall status of request execution."""

    COMPLETED = "completed"
    DENIED = "denied"
    FAILED = "failed"
    INVALID = "invalid"


class ModuleName(str, Enum):
    """Identifiers for pipeline processing modules."""

    PREPROCESSING = "Preprocessing"
    ANN = "ANN"
    LOGIC = "Logic"
    CSP = "CSP"
    SEARCH = "Search"
    RESPONSE = "Response"
