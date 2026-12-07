"""FastAPI / HTTP boundary schemas for the FRC Video Review & 4-Point Calibration UI.

Composes `calibration_schema.py` and `review_session_schema.py` into explicit
request/response contracts for browser-based homography calibration, frame slice
inspection, mentor bumper-override patching, and scouting payload export.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from calibration_schema import HomographyCalibrationConfig, HomographyQualityMetrics
from review_session_schema import (
    BumperOverrideAnnotation,
    MatchReviewSession,
    ReviewJobStatus,
)


class CalibrationPreviewRequest(BaseModel):
    """Browser calibration canvas payload requesting a homography matrix preview."""

    session_id: str = Field(..., min_length=4)
    calibration: HomographyCalibrationConfig


class CalibrationPreviewResponse(BaseModel):
    """Computed homography matrix and geometric conditioning diagnostics."""

    session_id: str = Field(..., min_length=4)
    homography_matrix_3x3: List[List[float]] = Field(..., min_length=3, max_length=3)
    quality: HomographyQualityMetrics
    accepted: bool

    @model_validator(mode="after")
    def validate_matrix_shape(self) -> "CalibrationPreviewResponse":
        for row in self.homography_matrix_3x3:
            if len(row) != 3:
                raise ValueError("homography_matrix_3x3 must be a 3x3 matrix")
        return self


class FrameInspectionSliceRequest(BaseModel):
    """Query parameters for fetching a bounded window of tracked frames in the UI."""

    session_id: str = Field(..., min_length=4)
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    include_unresolved_tracks: bool = Field(default=True)

    @model_validator(mode="after")
    def validate_window(self) -> "FrameInspectionSliceRequest":
        if self.end_frame < self.start_frame:
            raise ValueError("end_frame must be >= start_frame")
        if self.end_frame - self.start_frame > 1800:
            raise ValueError("Inspection slice cannot exceed 1800 frames per request")
        return self


class TrackletOverridePatchRequest(BaseModel):
    """Incremental mentor annotation update applied from the review timeline UI."""

    session_id: str = Field(..., min_length=4)
    overrides: List[BumperOverrideAnnotation] = Field(..., min_length=1)
    mark_ready_for_export: bool = Field(default=False)


class TrackletOverridePatchResponse(BaseModel):
    """Updated session state and stitch diagnostics returned after patching overrides."""

    session: MatchReviewSession
    applied_override_count: int = Field(..., ge=0)
    unresolved_track_ids: List[int] = Field(default_factory=list)


class SessionExportResponse(BaseModel):
    """Structured export envelope for TBA/Statbotics scouting table ingestion."""

    session_id: str = Field(..., min_length=4)
    match_key: str = Field(..., min_length=3)
    export_format: str = Field(default="json", pattern="^(json|csv|tba_sheet)$")
    record_count: int = Field(..., ge=0)
    records: List[Dict[str, object]] = Field(default_factory=list)


class ReviewApiRouteDescriptor(BaseModel):
    """OpenAPI-friendly route scaffolding entry for the review UI server."""

    method: str = Field(..., pattern="^(GET|POST|PATCH|DELETE)$")
    path: str = Field(..., min_length=2)
    summary: str = Field(..., min_length=4)
    request_schema: Optional[str] = None
    response_schema: str = Field(..., min_length=2)


class ReviewApiHealthResponse(BaseModel):
    """Service readiness payload for the FRC Video Review & Calibration backend."""

    service: str = Field(default="frc-vision-review-api")
    status: ReviewJobStatus = ReviewJobStatus.AWAITING_CALIBRATION
    active_sessions: int = Field(default=0, ge=0)
    routes: List[ReviewApiRouteDescriptor] = Field(default_factory=list)


def build_api_route_manifest() -> List[ReviewApiRouteDescriptor]:
    """Returns the canonical REST route contract for the Month 2 Video Review UI."""
    return [
        ReviewApiRouteDescriptor(
            method="GET",
            path="/api/v1/review/health",
            summary="Inspect review backend readiness and route manifest",
            request_schema=None,
            response_schema="ReviewApiHealthResponse",
        ),
        ReviewApiRouteDescriptor(
            method="POST",
            path="/api/v1/review/calibration/preview",
            summary="Solve 4-point planar homography and return reprojection quality",
            request_schema="CalibrationPreviewRequest",
            response_schema="CalibrationPreviewResponse",
        ),
        ReviewApiRouteDescriptor(
            method="POST",
            path="/api/v1/review/frames/slice",
            summary="Fetch bounded frame detections and field projections for timeline scrub",
            request_schema="FrameInspectionSliceRequest",
            response_schema="MatchReviewSession",
        ),
        ReviewApiRouteDescriptor(
            method="PATCH",
            path="/api/v1/review/overrides",
            summary="Apply mentor bumper-number override spans and recompute track stitches",
            request_schema="TrackletOverridePatchRequest",
            response_schema="TrackletOverridePatchResponse",
        ),
        ReviewApiRouteDescriptor(
            method="GET",
            path="/api/v1/review/sessions/{session_id}/export",
            summary="Export reconciled match scouting records for TBA/Statbotics sync",
            request_schema=None,
            response_schema="SessionExportResponse",
        ),
    ]
