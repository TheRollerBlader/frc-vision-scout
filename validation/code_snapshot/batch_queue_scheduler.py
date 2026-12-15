"""Priority-aware scheduling, retry backoff, and partition telemetry for batch FRC video jobs.

Advances the batch video queue contracts in `batch_queue_schema.py` with
starvation-guarded job selection, stage progress transitions, exponential retry
scheduling with dead-letter promotion, and queue partition metrics aggregation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from batch_queue_schema import (
    ORDERED_BATCH_STAGES,
    BatchJobStatus,
    BatchQueuePartitionSnapshot,
    BatchStageName,
    BatchVideoJobEnvelope,
    QueueJobPriority,
    StageProgressRecord,
    build_dead_letter_payload,
)

PRIORITY_BASE_WEIGHTS: Dict[QueueJobPriority, float] = {
    QueueJobPriority.LIVE_EVENT: 100.0,
    QueueJobPriority.STANDARD: 40.0,
    QueueJobPriority.BACKFILL: 10.0,
}


def compute_job_dispatch_score(
    envelope: BatchVideoJobEnvelope,
    now_utc: Optional[datetime] = None,
    aging_weight_per_minute: float = 1.5,
) -> float:
    """Computes effective scheduling score combining priority tier and queue wait aging."""
    if aging_weight_per_minute < 0.0:
        raise ValueError("aging_weight_per_minute must be non-negative")

    reference_time = now_utc or datetime.now(timezone.utc)
    queued_at = envelope.queued_at_utc
    if queued_at.tzinfo is None:
        queued_at = queued_at.replace(tzinfo=timezone.utc)
    if reference_time.tzinfo is None:
        reference_time = reference_time.replace(tzinfo=timezone.utc)

    wait_minutes = max(0.0, (reference_time - queued_at).total_seconds() / 60.0)
    base_score = PRIORITY_BASE_WEIGHTS[envelope.spec.priority]
    retry_penalty = max(0, envelope.attempt - 1) * 4.0
    return round(base_score + wait_minutes * aging_weight_per_minute - retry_penalty, 4)


def select_next_dispatchable_job(
    envelopes: Sequence[BatchVideoJobEnvelope],
    now_utc: Optional[datetime] = None,
    aging_weight_per_minute: float = 1.5,
) -> Optional[BatchVideoJobEnvelope]:
    """Selects the highest-scoring QUEUED or RETRYING job envelope, or None if idle."""
    reference_time = now_utc or datetime.now(timezone.utc)
    eligible = [
        env
        for env in envelopes
        if env.status in (BatchJobStatus.QUEUED, BatchJobStatus.RETRYING)
    ]
    if not eligible:
        return None

    return max(
        eligible,
        key=lambda env: (
            compute_job_dispatch_score(
                env,
                now_utc=reference_time,
                aging_weight_per_minute=aging_weight_per_minute,
            ),
            -env.queued_at_utc.timestamp(),
        ),
    )


def compute_retry_backoff_seconds(
    attempt: int,
    base_delay_seconds: float = 15.0,
    max_delay_seconds: float = 900.0,
    jitter_seed: int = 0,
) -> float:
    """Computes capped exponential backoff with deterministic +/-10% jitter."""
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    if base_delay_seconds <= 0.0 or max_delay_seconds < base_delay_seconds:
        raise ValueError("Invalid backoff delay bounds")

    raw_delay = min(max_delay_seconds, base_delay_seconds * (2 ** (attempt - 1)))
    # Deterministic hash-free jitter in [-0.10, +0.10]
    jitter_fraction = (((jitter_seed * 37 + attempt * 13) % 21) - 10) / 100.0
    return round(min(max_delay_seconds, max(1.0, raw_delay * (1.0 + jitter_fraction))), 3)


def advance_job_stage_progress(
    envelope: BatchVideoJobEnvelope,
    stage: BatchStageName,
    frames_processed: int,
    duration_ms: float,
    total_frames: Optional[int] = None,
    worker_id: Optional[str] = None,
    now_utc: Optional[datetime] = None,
) -> BatchVideoJobEnvelope:
    """Updates a specific stage's telemetry and advances overall job completion status."""
    if frames_processed < 0 or duration_ms < 0.0:
        raise ValueError("frames_processed and duration_ms must be non-negative")

    reference_time = now_utc or datetime.now(timezone.utc)
    updated_stages: List[StageProgressRecord] = []
    matched = False

    for record in envelope.stages:
        if record.stage != stage:
            updated_stages.append(record)
            continue

        matched = True
        resolved_total = total_frames if total_frames is not None else record.total_frames
        stage_done = resolved_total > 0 and frames_processed >= resolved_total
        updated_stages.append(
            record.model_copy(
                update={
                    "frames_processed": frames_processed,
                    "total_frames": resolved_total,
                    "duration_ms": duration_ms,
                    "status": BatchJobStatus.COMPLETED if stage_done else BatchJobStatus.RUNNING,
                    "error_message": None,
                }
            )
        )

    if not matched:
        raise ValueError(f"Stage {stage.value} is not present on job {envelope.spec.job_id}")

    all_completed = len(updated_stages) > 0 and all(
        s.status == BatchJobStatus.COMPLETED for s in updated_stages
    )
    next_status = BatchJobStatus.COMPLETED if all_completed else BatchJobStatus.RUNNING

    return envelope.model_copy(
        update={
            "stages": updated_stages,
            "status": next_status,
            "worker_id": worker_id or envelope.worker_id,
            "started_at_utc": envelope.started_at_utc or reference_time,
            "finished_at_utc": reference_time if all_completed else envelope.finished_at_utc,
        }
    )


def handle_stage_failure(
    envelope: BatchVideoJobEnvelope,
    failed_stage: BatchStageName,
    error_message: str,
    now_utc: Optional[datetime] = None,
) -> Tuple[BatchVideoJobEnvelope, Optional[datetime]]:
    """Transitions a failed job to RETRYING with next retry ETA, or DEAD_LETTER if exhausted."""
    cleaned_err = error_message.strip()
    if not cleaned_err:
        raise ValueError("error_message must be non-empty")

    reference_time = now_utc or datetime.now(timezone.utc)
    updated_stages = [
        rec.model_copy(update={"status": BatchJobStatus.FAILED, "error_message": cleaned_err})
        if rec.stage == failed_stage
        else rec
        for rec in envelope.stages
    ]
    with_failed_stage = envelope.model_copy(update={"stages": updated_stages})

    max_attempts = envelope.spec.max_retries + 1
    if envelope.attempt >= max_attempts:
        dlq = build_dead_letter_payload(
            with_failed_stage,
            f"Exhausted {max_attempts} attempt(s) at stage {failed_stage.value}: {cleaned_err}",
        )
        return dlq, None

    backoff_sec = compute_retry_backoff_seconds(
        envelope.attempt,
        jitter_seed=len(envelope.spec.job_id),
    )
    next_attempt_at = reference_time + timedelta(seconds=backoff_sec)
    retrying = with_failed_stage.model_copy(
        update={
            "status": BatchJobStatus.RETRYING,
            "attempt": envelope.attempt + 1,
        }
    )
    return retrying, next_attempt_at


def estimate_pipeline_throughput_fps(envelope: BatchVideoJobEnvelope) -> float:
    """Computes effective end-to-end processed frames per second across timed stages."""
    total_ms = sum(s.duration_ms for s in envelope.stages)
    if total_ms <= 0.0:
        return 0.0

    # Use maximum frame count reached across vision stages to reflect video frames traversed
    max_frames = max((s.frames_processed for s in envelope.stages), default=0)
    return round(max_frames / (total_ms / 1000.0), 3)


def summarize_queue_partition(
    queue_name: str,
    envelopes: Iterable[BatchVideoJobEnvelope],
) -> BatchQueuePartitionSnapshot:
    """Aggregates queue status counts and active per-stage backlog across job envelopes."""
    queued = 0
    running = 0
    completed = 0
    dead_letter = 0
    stage_backlog: Dict[BatchStageName, int] = {stage: 0 for stage in ORDERED_BATCH_STAGES}

    for env in envelopes:
        if env.status in (BatchJobStatus.QUEUED, BatchJobStatus.RETRYING):
            queued += 1
        elif env.status == BatchJobStatus.RUNNING:
            running += 1
        elif env.status == BatchJobStatus.COMPLETED:
            completed += 1
        elif env.status == BatchJobStatus.DEAD_LETTER:
            dead_letter += 1

        if env.status in (BatchJobStatus.QUEUED, BatchJobStatus.RUNNING, BatchJobStatus.RETRYING):
            for rec in env.stages:
                if rec.status != BatchJobStatus.COMPLETED:
                    stage_backlog[rec.stage] += 1
                    break

    return BatchQueuePartitionSnapshot(
        queue_name=queue_name,
        queued_count=queued,
        running_count=running,
        completed_count=completed,
        dead_letter_count=dead_letter,
        stage_backlog_counts=stage_backlog,
    )
