"""Exceptions raised for service lifecycle and initialization failures.

These errors distinguish setup problems from structured per-frame failures.
"""


class CrowdCountingIntegrationError(Exception):
    """Base exception for dashboard integration failures."""


class ServiceInitializationError(CrowdCountingIntegrationError):
    """Raised when configuration, checkpoint, or model initialization fails."""


class ServiceClosedError(CrowdCountingIntegrationError):
    """Raised when an operation is requested after service shutdown."""
