"""Typed JSON-compatible response shapes returned by the integration service.

Definitions document the stable frame-result and per-zone payload fields.
"""

from typing import Literal, TypedDict


class ZoneResult(TypedDict):
    zone_name: str
    count: int


class CrowdCountingResult(TypedDict):
    success: bool
    camera_id: str
    timestamp: str
    crowd_count: int | None
    threshold: float
    processing_time_ms: float | None
    inference_time_ms: float | None
    zone_results: list[ZoneResult] | None
    zone_status: Literal[
        "available",
        "unavailable",
        "invalid_configuration",
        "invalid_result",
    ]
    status: Literal["success", "error"]
    error: str | None
