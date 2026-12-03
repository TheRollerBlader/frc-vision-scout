"""Persistence, TBA schedule seeding, and ScoutingSyncEngine integration
for FRC Video Review sessions and batch worker queues.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from match_schedule_stream import ScheduledMatchJob
from review_reconciler import ReconciliationReport
from review_session_schema import (
    BatchQueueJobReceipt,
    BatchQueueJobRequest,
    MatchReviewSession,
    ReviewJobStatus,
    VideoSourceMetadata,
)
from scouting_sync_engine import MatchScoutingRecord, ScoutingSyncEngine, StatboticsEPA


def seed_review_session_from_job(
    job: ScheduledMatchJob,
    video_uri: str,
    *,
    fps: float = 30.0,
    total_frames: int = 4500,
    width_px: int = 1920,
    height_px: int = 1080,
    session_id: Optional[str] = None,
) -> MatchReviewSession:
    """Builds a validated MatchReviewSession seeded from a ScheduledMatchJob."""
    resolved_id = session_id or f"rev_{job.match_key}"
    if len(resolved_id) < 4:
        resolved_id = f"rev_{resolved_id}"

    return MatchReviewSession(
        session_id=resolved_id,
        video=VideoSourceMetadata(
            match_key=job.match_key,
            video_uri=video_uri,
            fps=fps,
            total_frames=total_frames,
            width_px=width_px,
            height_px=height_px,
        ),
        status=ReviewJobStatus.AWAITING_CALIBRATION,
    )


def save_session_json(session: MatchReviewSession, path: Path) -> Path:
    """Atomically serializes a MatchReviewSession to JSON on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return path


def load_session_json(path: Path) -> MatchReviewSession:
    """Loads and validates a persisted MatchReviewSession JSON file."""
    raw = path.read_text(encoding="utf-8")
    return MatchReviewSession.model_validate_json(raw)


def export_reconciled_scouting_records(
    report: ReconciliationReport,
    tba_match_data: Optional[Dict[str, Any]],
    sync_engine: ScoutingSyncEngine,
    *,
    team_cycles: Optional[Dict[int, Dict[str, Any]]] = None,
    statbotics_cache: Optional[Dict[int, StatboticsEPA]] = None,
) -> List[MatchScoutingRecord]:
    """Combines tracklet identity/confidence from a ReconciliationReport with
    cycle observations and delegates TBA/Statbotics correlation to ScoutingSyncEngine.
    """
    cycles_input = team_cycles or {}
    vision_detected: Dict[int, Dict[str, Any]] = {}

    for track in report.tracks:
        if track.resolved_team is None:
            continue
        team_num = track.resolved_team
        base_cycles = cycles_input.get(team_num, {})
        existing = vision_detected.get(team_num)

        # Keep highest-confidence track metadata when a team has multiple tracklets
        if existing is None or track.confidence_score > existing.get("confidence", 0.0):
            vision_detected[team_num] = {
                "alliance": track.resolved_alliance.value,
                "auto_cycles": int(base_cycles.get("auto_cycles", 0)),
                "teleop_cycles": int(base_cycles.get("teleop_cycles", 0)),
                "confidence": round(float(track.confidence_score), 4),
            }

    return sync_engine.correlate_match(
        match_key=report.match_key,
        tba_match_data=tba_match_data,
        vision_detected_cycles=vision_detected,
        statbotics_cache=statbotics_cache,
    )


def submit_batch_review_queue(
    request: BatchQueueJobRequest,
    queue_dir: Path,
    *,
    job_id: Optional[str] = None,
) -> BatchQueueJobReceipt:
    """Persists batch review sessions and writes a worker queue manifest JSON."""
    queue_dir.mkdir(parents=True, exist_ok=True)
    resolved_job_id = job_id or f"batch_{request.event_key}_{uuid.uuid4().hex[:8]}"

    sessions_dir = queue_dir / "sessions"
    session_paths: List[str] = []
    for session in request.sessions:
        target = sessions_dir / f"{session.session_id}.json"
        save_session_json(session, target)
        session_paths.append(str(target))

    manifest_path = queue_dir / f"{resolved_job_id}_manifest.json"
    manifest = {
        "job_id": resolved_job_id,
        "event_key": request.event_key,
        "sample_stride": request.sample_stride,
        "export_to_tba_sheet": request.export_to_tba_sheet,
        "session_files": session_paths,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return BatchQueueJobReceipt(
        job_id=resolved_job_id,
        event_key=request.event_key,
        queued_match_count=len(request.sessions),
        status=ReviewJobStatus.QUEUED,
    )
