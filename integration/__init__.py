"""Public, frame-based integration API for the P2PNet crowd-counting project.

Exports the reusable service and its documented lifecycle exceptions.
"""

from integration.crowd_counting_service import CrowdCountingService
from integration.exceptions import (
    CrowdCountingIntegrationError,
    ServiceClosedError,
    ServiceInitializationError,
)

__all__ = [
    "CrowdCountingIntegrationError",
    "CrowdCountingService",
    "ServiceClosedError",
    "ServiceInitializationError",
]
