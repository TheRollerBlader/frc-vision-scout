"""Boundary and invariant tests for batch FRC video queue scheduling and telemetry."""

from datetime import datetime, timedelta, timezone
import pytest

from batch_queue_scheduler import (
    advance_job_stage_progress,
    compute_job_dispatch_score,
    compute_retry_backoff_seconds,
    estimate_pipeline_throughput_fps,
    handle_stage_failure,
    select_next_dispatchable_job,
    summarize_queue_partition,
)
from batch_queue_schema import (
    BatchJobStatus,
    BatchStageName,
    BatchVideoJobEnvelope,
    BatchVideoJobSpec,
    QueueJobPriority,
    VideoSourceOrigin,
    build_job_stage_pipeline,
)


def _envelope(
    job_id: str,
    priority: QueueJobPriority = QueueJobPriority.STANDARD,
    status: BatchJobStatus = BatchJobStatus.QUEUED,
    queued_at: datetime | None = None,
    attempt: int = 1,
    max_retries: int = 2,
    total_frames: int = 600,
) -> BatchVideoJobEnvelope:
    spec = BatchVideoJobSpec(
        job_id=job_id,
        event_key="2026txda",
        match_key=f"2026txda_{job_id}",
        video_uri=f"/videos/{job_id}.mp4",
        source_origin=VideoSourceOrigin.LOCAL_MP4,
        priority=priority,
        max_retries=max_retries,
    )
    return BatchVideoJobEnvelope(
        spec=spec,
        status=status,
        attempt=attempt,
        queued_at_utc=queued_at or datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc),
        stages=build_job_stage_pipeline(total_frames=total_frames),
    )


def test_dispatch_selection_ignores_terminal_jobs_and_handles_empty_queue() -> None:
    now = datetime(2026, 12, 18, 12, 15, 0, tzinfo=timezone.utc)
    assert select_next_dispatchable_job([], now_utc=now) is None

    completed = _envelope("qm01", status=BatchJobStatus.COMPLETED, queued_at=now - timedelta(hours=2))
    dlq = _envelope("qm02", status=BatchJobStatus.DEAD_LETTER, queued_at=now - timedelta(hours=3))
    running = _envelope("qm03", status=BatchJobStatus.RUNNING, queued_at=now - timedelta(hours=1))
    assert select_next_dispatchable_job([completed, dlq, running], now_utc=now) is None


def test_dispatch_score_normalizes_naive_datetimes_and_penalizes_retries() -> None:
    naive_queued = datetime(2026, 12, 18, 12, 0, 0)
    naive_now = datetime(2026, 12, 18, 12, 10, 0)

    first_try = _envelope("qm04", QueueJobPriority.STANDARD, queued_at=naive_queued, attempt=1)
    second_try = _envelope("qm05", QueueJobPriority.STANDARD, queued_at=naive_queued, attempt=2)

    score_first = compute_job_dispatch_score(first_try, now_utc=naive_now)
    score_second = compute_job_dispatch_score(second_try, now_utc=naive_now)
    assert score_first == pytest.approx(55.0, abs=1e-4)
    assert score_second == pytest.approx(51.0, abs=1e-4)

    with pytest.raises(ValueError, match="aging_weight_per_minute"):
        compute_job_dispatch_score(first_try, now_utc=naive_now, aging_weight_per_minute=-0.5)


def test_retry_backoff_caps_and_validates_inputs() -> None:
    capped = compute_retry_backoff_seconds(
        attempt=10,
        base_delay_seconds=15.0,
        max_delay_seconds=120.0,
        jitter_seed=4,
    )
    assert capped <= 120.0

    with pytest.raises(ValueError, match="attempt"):
        compute_retry_backoff_seconds(attempt=0)

    with pytest.raises(ValueError, match="Invalid backoff"):
        compute_retry_backoff_seconds(attempt=1, base_delay_seconds=50.0, max_delay_seconds=10.0)


def test_stage_progression_partial_run_and_error_guards() -> None:
    now = datetime(2026, 12, 18, 12, 20, 0, tzinfo=timezone.utc)
    env = _envelope("qm06", total_frames=1000)

    partial = advance_job_stage_progress(
        env,
        stage=BatchStageName.YOLO_DETECTION,
        frames_processed=400,
        duration_ms=2000.0,
        worker_id="gpu-02",
        now_utc=now,
    )
    assert partial.status == BatchJobStatus.RUNNING
    assert partial.finished_at_utc is None
    assert partial.started_at_utc == now
    assert estimate_pipeline_throughput_fps(partial) == pytest.approx(200.0, abs=1e-3)

    assert estimate_pipeline_throughput_fps(env) == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        advance_job_stage_progress(env, BatchStageName.INGEST_DOWNLOAD, frames_processed=-1, duration_ms=10.0)

    with pytest.raises(ValueError, match="error_message"):
        handle_stage_failure(env, BatchStageName.INGEST_DOWNLOAD, "   ")

    empty_snap = summarize_queue_partition("backfill", [])
    assert empty_snap.queued_count == 0
    assert empty_snap.running_count == 0
    assert empty_snap.completed_count == 0
    assert empty_snap.dead_letter_count == 0
    assert all(count == 0 for count in empty_snap.stage_backlog_counts.values())
