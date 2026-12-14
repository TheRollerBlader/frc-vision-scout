"""Pydantic v2 contracts for batch FRC match video processing queues and worker pipelines.

Defines validated job specifications, multi-stage pipeline progress tracking,
retry/dead-letter envelopes, and queue partition metrics for distributed Celery/Redis
or local worker execution of YOLO + ByteTrack + Bumper OCR + Homography jobs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator


class VideoSourceOrigin(str, Enum):
    """Supported match video ingestion sources."""

    YOUTUBE_VOD = "youtube_vod"
    LOCAL_MP4 = "local_mp4"
    TWITCH_VOD = "twitch_vod"
    RTSP_CAPTURE = "rtsp_capture"


class QueueJobPriority(str, Enum):
    """Scheduling priority tiers for batch video processing."""

    LIVE_EVENT = "live_event"
    STANDARD = "standard"
    BACKFILL = "backfill"


class BatchStageName(str, Enum):
    """Ordered pipeline stages for an FRC vision scouting job."""

    INGEST_DOWNLOAD = "ingest_download"
    FRAME_EXTRACTION = "frame_extraction"
    YOLO_DETECTION = "yolo_detection"
    BYTETRACK_ASSOCIATION = "bytetrack_association"
    BUMPER_OCR_CONSENSUS = "bumper_ocr_consensus"
    HOMOGRAPHY_PROJECTION = "homography_projection"
    SCOUTING_EXPORT = "scouting_export"


ORDERED_BATCH_STAGES: Tuple[BatchStageName, ...] = (
    BatchStageName.INGEST_DOWNLOAD,
    BatchStageName.FRAME_EXTRACTION,
    BatchStageName.YOLO_DETECTION,
    BatchStageName.BYTETRACK_ASSOCIATION,
    BatchStageName.BUMPER_OCR_CONSENSUS,
    BatchStageName.HOMOGRAPHY_PROJECTION,
    BatchStageName.SCOUTING_EXPORT,
)


class BatchJobStatus(str, Enum):
    """Lifecycle states of a queued match video job or pipeline stage."""

    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    DEAD_LETTER = "dead_letter"


class StageProgressRecord(BaseModel):
    """Per-stage execution telemetry and frame throughput progress."""

    stage: BatchStageName
    status: BatchJobStatus = BatchJobStatus.QUEUED
    frames_processed: int = Field(default=0, ge=0)
    total_frames: int = Field(default=0, ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    error_message: Optional[str] = None

    @model_validator(mode="after")
    def validate_frame_counts(self) -> "StageProgressRecord":
        if self.total_frames > 0 and self.frames_processed > self.total_frames:
            raise ValueError(
                f"frames_processed ({self.frames_processed}) cannot exceed total_frames ({self.total_frames})"
            )
        return self


class BatchVideoJobSpec(BaseModel):
    """Immutable specification submitted to enqueue an FRC match video job."""

    job_id: str = Field(..., min_length=4, max_length=128)
    event_key: str = Field(..., min_length=4, max_length=32)
    match_key: str = Field(..., min_length=4, max_length=64)
    video_uri: str = Field(..., min_length=3)
    source_origin: VideoSourceOrigin = VideoSourceOrigin.YOUTUBE_VOD
    priority: QueueJobPriority = QueueJobPriority.STANDARD
    target_fps: float = Field(default=30.0, gt=0.0, le=120.0)
    detector_model: str = Field(default="yolo11n-frc.pt", min_length=3)
    enable_bumper_ocr: bool = Field(default=True)
    calibration_id: Optional[str] = None
    max_retries: int = Field(default=3, ge=0, le=10)


class BatchVideoJobEnvelope(BaseModel):
    """Full stateful worker envelope tracked across retries and stage transitions."""

    spec: BatchVideoJobSpec
    status: BatchJobStatus = BatchJobStatus.QUEUED
    attempt: int = Field(default=1, ge=1)
    worker_id: Optional[str] = None
    queued_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at_utc: Optional[datetime] = None
    finished_at_utc: Optional[datetime] = None
    stages: List[StageProgressRecord] = Field(default_factory=list)
    dead_letter_reason: Optional[str] = None

    @model_validator(mode="after")
    def validate_attempt_limits(self) -> "BatchVideoJobEnvelope":
        if self.attempt > self.spec.max_retries + 1:
            raise ValueError(
                f"attempt ({self.attempt}) exceeds max_retries + 1 ({self.spec.max_retries + 1})"
            )
        if self.started_at_utc and self.finished_at_utc:
            if self.finished_at_utc < self.started_at_utc:
                raise ValueError("finished_at_utc cannot precede started_at_utc")
        return self


class BatchQueuePartitionSnapshot(BaseModel):
    """Aggregate health snapshot for a queue partition (e.g. live_event or backfill)."""

    queue_name: str = Field(..., min_length=2)
    queued_count: int = Field(default=0, ge=0)
    running_count: int = Field(default=0, ge=0)
    completed_count: int = Field(default=0, ge=0)
    dead_letter_count: int = Field(default=0, ge=0)
    stage_backlog_counts: Dict[BatchStageName, int] = Field(default_factory=dict)


def build_job_stage_pipeline(total_frames: int = 0) -> List[StageProgressRecord]:
    """Initializes the ordered 7-stage pipeline records for a newly queued match job."""
    if total_frames < 0:
        raise ValueError("total_frames must be non-negative")
    return [
        StageProgressRecord(stage=stage, total_frames=total_frames)
        for stage in ORDERED_BATCH_STAGES
    ]


def compute_job_completion_ratio(envelope: BatchVideoJobEnvelope) -> float:
    """Computes normalized [0.0, 1.0] job completion across all configured pipeline stages."""
    if not envelope.stages:
        return 1.0 if envelope.status == BatchJobStatus.COMPLETED else 0.0

    stage_fractions: List[float] = []
    for record in envelope.stages:
        if record.status == BatchJobStatus.COMPLETED:
            stage_fractions.append(1.0)
        elif record.total_frames > 0:
            stage_fractions.append(min(1.0, record.frames_processed / record.total_frames))
        else:
            stage_fractions.append(0.0)

    return round(sum(stage_fractions) / len(stage_fractions), 4)


def build_dead_letter_payload(
    envelope: BatchVideoJobEnvelope,
    reason: str,
) -> BatchVideoJobEnvelope:
    """Transitions a job envelope to DEAD_LETTER with a UTC finish timestamp and reason."""
    cleaned_reason = reason.strip()
    if not cleaned_reason:
        raise ValueError("dead-letter reason must be non-empty")

    now = datetime.now(timezone.utc)
    return envelope.model_copy(
        update={
            "status": BatchJobStatus.DEAD_LETTER,
            "finished_at_utc": now,
            "dead_letter_reason": cleaned_reason,
        }
    )
