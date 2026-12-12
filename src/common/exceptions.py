"""Custom exception hierarchy for the Smart Campus AI System.

All application exceptions inherit from SmartCampusError to ensure controlled,
explainable error handling without unhandled runtime crashes.
"""

from typing import Optional


class SmartCampusError(Exception):
    """Base exception for all domain-specific errors in the system."""

    def __init__(self, message: str, details: Optional[str] = None) -> None:
        """Initialize the base exception.

        Args:
            message: Human-readable error description.
            details: Optional diagnostic details or context.

        Returns:
            None.
        """
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict:
        """Convert the exception into a structured dictionary representation.

        Args:
            None.

        Returns:
            Dictionary with error type, message, and optional details.
        """
        data = {
            "error_type": self.__class__.__name__,
            "message": self.message,
        }
        if self.details is not None:
            data["details"] = self.details
        return data


class ValidationError(SmartCampusError):
    """Raised when request payload fails schema, type, or range validation."""

    def __init__(self, message: str, details: Optional[str] = None) -> None:
        """Initialize validation error.

        Args:
            message: Explanation of the validation failure.
            details: Optional specific field or schema information.

        Returns:
            None.
        """
        super().__init__(message, details)


class UnknownLocationError(SmartCampusError):
    """Raised when a requested campus location node does not exist in the graph."""

    def __init__(self, location: str, details: Optional[str] = None) -> None:
        """Initialize unknown location error.

        Args:
            location: Name of the invalid location.
            details: Optional guidance or list of recognized nodes.

        Returns:
            None.
        """
        msg = f"Unknown campus location: '{location}'"
        super().__init__(msg, details)
        self.location = location


class NoRouteError(SmartCampusError):
    """Raised when no navigable path exists between origin and destination."""

    def __init__(self, origin: str, destination: str, details: Optional[str] = None) -> None:
        """Initialize no route error.

        Args:
            origin: Starting campus location node.
            destination: Target campus location node.
            details: Optional explanation (e.g. disconnected component).

        Returns:
            None.
        """
        msg = f"No route exists from '{origin}' to '{destination}'"
        super().__init__(msg, details)
        self.origin = origin
        self.destination = destination


class NoSolutionError(SmartCampusError):
    """Raised when CSP solver cannot find any conflict-free schedule assignment."""

    def __init__(self, message: str, blocking_constraint: Optional[str] = None) -> None:
        """Initialize no solution error for scheduling.

        Args:
            message: Human-readable explanation of why scheduling failed.
            blocking_constraint: The constraint or variable causing the failure.

        Returns:
            None.
        """
        super().__init__(message, details=blocking_constraint)
        self.blocking_constraint = blocking_constraint


class KBConsistencyError(SmartCampusError):
    """Raised when the knowledge base contains malformed rules or predicate conflicts."""

    def __init__(self, message: str, details: Optional[str] = None) -> None:
        """Initialize KB consistency error.

        Args:
            message: Description of the malformed rule or fact.
            details: Optional rule identifier or predicate signature mismatch.

        Returns:
            None.
        """
        super().__init__(message, details)
