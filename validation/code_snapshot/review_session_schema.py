"""Pydantic schemas and workflow contracts for FRC video review & batch calibration jobs.

Supports the Month 2 Video Review & Calibration UI and Redis/Celery batch queue
architecture described in the 3-Year Master Roadmap.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from calibration_schema import HomographyCalibrationConfig


class ReviewJobStatus(str, Enum):
    QUEUED = "queued"
    EXTRACTING_FRAMES = "extracting_frames"
    TRACKING = "tracking"
    AWAITING_CALIBRATION = "awaiting_calibration"
    COMPLETED = "completed"
    FAILED = "failed"


class AllianceColor(str, Enum):
    RED = "red"
    BLUE = "blue"
    UNKNOWN = "unknown"


class VideoSourceMetadata(BaseModel):
    """Validated metadata for an uploaded or TBA-linked FRC match video."""

    match_key: str = Field(..., min_length=3, description="TBA match key e.g. '2026txda_qm14'")
    video_uri: str = Field(..., min_length=1, description="Local path or object-storage URI")
    fps: float = Field(..., gt=0.0, le=240.0, description="Source frame rate")
    total_frames: int = Field(..., ge=1, description="Total decoded frames")
    width_px: int = Field(..., ge=320, le=7680)
    height_px: int = Field(..., ge=240, le=4320)

    @property
    def duration_seconds(self) -> float:
        return self.total_frames / self.fps


class BumperOverrideAnnotation(BaseModel):
    """Human mentor correction for an occluded or motion-blurred robot track."""

    track_id: int = Field(..., ge=0)
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    team_number: int = Field(..., ge=1, le=99999)
    alliance: AllianceColor
    reviewer_note: Optional[str] = Field(default=None, max_length=280)

    @model_validator(mode="after")
    def validate_frame_span(self) -> "BumperOverrideAnnotation":
        if self.end_frame < self.start_frame:
            raise ValueError("end_frame must be >= start_frame")
        return self


class MatchReviewSession(BaseModel):
    """Complete state payload exchanged between the Video Review UI and vision backend."""

    session_id: str = Field(..., min_length=4)
    video: VideoSourceMetadata
    calibration: Optional[HomographyCalibrationConfig] = None
    bumper_overrides: List[BumperOverrideAnnotation] = Field(default_factory=list)
    status: ReviewJobStatus = ReviewJobStatus.AWAITING_CALIBRATION
    review_timestamps_sec: List[float] = Field(default_factory=list)

    @field_validator("review_timestamps_sec")
    @classmethod
    def validate_timestamps(cls, values: List[float]) -> List[float]:
        for t in values:
            if t < 0.0:
                raise ValueError("Review timestamps must be non-negative")
        return sorted(values)

    @model_validator(mode="after")
    def validate_overrides_within_video(self) -> "MatchReviewSession":
        for ov in self.bumper_overrides:
            if ov.end_frame >= self.video.total_frames:
                raise ValueError(
                    f"Override end_frame {ov.end_frame} exceeds total_frames {self.video.total_frames}"
                )
        return self


class BatchQueueJobRequest(BaseModel):
    """Payload submitted to the batch video processing worker queue."""

    event_key: str = Field(..., min_length=4, description="TBA event key e.g. '2026txda'")
    sessions: List[MatchReviewSession] = Field(..., min_length=1)
    sample_stride: int = Field(default=2, ge=1, le=30)
    export_to_tba_sheet: bool = Field(default=False)


class BatchQueueJobReceipt(BaseModel):
    """Worker acknowledgment returned when a batch processing job is enqueued."""

    job_id: str = Field(..., min_length=4)
    event_key: str = Field(..., min_length=4)
    queued_match_count: int = Field(..., ge=1)
    status: ReviewJobStatus = ReviewJobStatus.QUEUED
