"""Unit tests for batch FRC video queue priority scheduling, retries, and telemetry."""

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


def _make_envelope(
    job_id: str,
    priority: QueueJobPriority,
    queued_at: datetime,
    total_frames: int = 1000,
    max_retries: int = 2,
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
        queued_at_utc=queued_at,
        stages=build_job_stage_pipeline(total_frames=total_frames),
    )


def test_priority_and_aging_prevents_backfill_starvation() -> None:
    now = datetime(2026, 12, 15, 16, 0, 0, tzinfo=timezone.utc)
    fresh_live = _make_envelope("qm10", QueueJobPriority.LIVE_EVENT, now - timedelta(minutes=2))
    aged_backfill = _make_envelope("qm01", QueueJobPriority.BACKFILL, now - timedelta(minutes=80))

    assert compute_job_dispatch_score(aged_backfill, now_utc=now) > compute_job_dispatch_score(
        fresh_live, now_utc=now
    )
    picked = select_next_dispatchable_job([fresh_live, aged_backfill], now_utc=now)
    assert picked is not None
    assert picked.spec.job_id == "qm01"


def test_stage_progression_throughput_and_completion() -> None:
    now = datetime(2026, 12, 15, 16, 5, 0, tzinfo=timezone.utc)
    env = _make_envelope("qm20", QueueJobPriority.STANDARD, now, total_frames=300)

    for stage in [s.stage for s in env.stages]:
        env = advance_job_stage_progress(
            env,
            stage=stage,
            frames_processed=300,
            duration_ms=1000.0,
            worker_id="gpu-01",
            now_utc=now,
        )

    assert env.status == BatchJobStatus.COMPLETED
    assert env.finished_at_utc == now
    assert estimate_pipeline_throughput_fps(env) == pytest.approx(300.0 / 7.0, abs=1e-3)


def test_failure_retry_backoff_and_dead_letter_promotion() -> None:
    now = datetime(2026, 12, 15, 16, 10, 0, tzinfo=timezone.utc)
    env = _make_envelope("qm30", QueueJobPriority.LIVE_EVENT, now, max_retries=1)

    retry_env, next_eta = handle_stage_failure(
        env,
        BatchStageName.YOLO_DETECTION,
        "TensorRT engine warmup timeout",
        now_utc=now,
    )
    assert retry_env.status == BatchJobStatus.RETRYING
    assert retry_env.attempt == 2
    assert next_eta is not None and next_eta > now

    dlq_env, no_eta = handle_stage_failure(
        retry_env,
        BatchStageName.YOLO_DETECTION,
        "CUDA out of memory",
        now_utc=now + timedelta(seconds=30),
    )
    assert dlq_env.status == BatchJobStatus.DEAD_LETTER
    assert no_eta is None
    assert "Exhausted 2 attempt(s)" in (dlq_env.dead_letter_reason or "")
    assert compute_retry_backoff_seconds(2, base_delay_seconds=10.0) >= 18.0

    snapshot = summarize_queue_partition("live_event", [env, retry_env, dlq_env])
    assert snapshot.queued_count == 2
    assert snapshot.dead_letter_count == 1
    assert snapshot.stage_backlog_counts[BatchStageName.INGEST_DOWNLOAD] == 2
