"""Unit tests for the FRC batch video processing queue & stage pipeline contracts."""

from datetime import datetime, timedelta, timezone
import pytest
from pydantic import ValidationError

from batch_queue_schema import (
    BatchJobStatus,
    BatchQueuePartitionSnapshot,
    BatchStageName,
    BatchVideoJobEnvelope,
    BatchVideoJobSpec,
    QueueJobPriority,
    StageProgressRecord,
    VideoSourceOrigin,
    build_dead_letter_payload,
    build_job_stage_pipeline,
    compute_job_completion_ratio,
)


def test_batch_job_spec_and_stage_pipeline_initialization() -> None:
    spec = BatchVideoJobSpec(
        job_id="job-2026txda-qm14",
        event_key="2026txda",
        match_key="2026txda_qm14",
        video_uri="https://youtube.com/watch?v=dQw4w9WgXcQ",
        source_origin=VideoSourceOrigin.YOUTUBE_VOD,
        priority=QueueJobPriority.LIVE_EVENT,
    )
    stages = build_job_stage_pipeline(total_frames=4500)
    assert len(stages) == 7
    assert stages[0].stage == BatchStageName.INGEST_DOWNLOAD
    assert stages[-1].stage == BatchStageName.SCOUTING_EXPORT

    envelope = BatchVideoJobEnvelope(spec=spec, stages=stages)
    assert compute_job_completion_ratio(envelope) == 0.0


def test_stage_and_envelope_validation_boundaries() -> None:
    with pytest.raises(ValidationError):
        StageProgressRecord(
            stage=BatchStageName.YOLO_DETECTION,
            frames_processed=101,
            total_frames=100,
        )

    spec = BatchVideoJobSpec(
        job_id="job-2026txda-qm15",
        event_key="2026txda",
        match_key="2026txda_qm15",
        video_uri="/data/matches/qm15.mp4",
        source_origin=VideoSourceOrigin.LOCAL_MP4,
        max_retries=2,
    )
    with pytest.raises(ValidationError):
        BatchVideoJobEnvelope(spec=spec, attempt=4)

    now = datetime.now(timezone.utc)
    with pytest.raises(ValidationError):
        BatchVideoJobEnvelope(
            spec=spec,
            started_at_utc=now,
            finished_at_utc=now - timedelta(seconds=5),
        )


def test_completion_ratio_and_dead_letter_transition() -> None:
    spec = BatchVideoJobSpec(
        job_id="job-2026txda-qm16",
        event_key="2026txda",
        match_key="2026txda_qm16",
        video_uri="/data/matches/qm16.mp4",
        source_origin=VideoSourceOrigin.LOCAL_MP4,
    )
    stages = build_job_stage_pipeline(total_frames=1000)
    stages[0] = stages[0].model_copy(update={"status": BatchJobStatus.COMPLETED, "frames_processed": 1000})
    stages[1] = stages[1].model_copy(update={"status": BatchJobStatus.RUNNING, "frames_processed": 500})

    envelope = BatchVideoJobEnvelope(
        spec=spec,
        status=BatchJobStatus.RUNNING,
        worker_id="gpu-worker-01",
        stages=stages,
    )
    ratio = compute_job_completion_ratio(envelope)
    assert ratio == pytest.approx(1.5 / 7.0, abs=1e-4)

    dlq = build_dead_letter_payload(envelope, "CUDA OOM on frame 500")
    assert dlq.status == BatchJobStatus.DEAD_LETTER
    assert dlq.dead_letter_reason == "CUDA OOM on frame 500"
    assert dlq.finished_at_utc is not None

    snapshot = BatchQueuePartitionSnapshot(
        queue_name="live_event",
        queued_count=3,
        running_count=1,
        completed_count=12,
        dead_letter_count=1,
    )
    assert snapshot.queue_name == "live_event"
