"""Core computation handlers implementing the FRC Video Review & Calibration HTTP contracts.

Bridges `review_api_contract.py` schemas with `FieldHomography`,
`evaluate_homography_quality`, `reconcile_track_detections`, and
`export_reconciled_scouting_records`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from bumper_filter import BumperDetection
from calibration_schema import evaluate_homography_quality
from homography import FieldHomography
from review_api_contract import (
    CalibrationPreviewRequest,
    CalibrationPreviewResponse,
    FrameInspectionSliceRequest,
    SessionExportResponse,
    TrackletOverridePatchRequest,
    TrackletOverridePatchResponse,
)
from review_reconciler import ReconciliationReport, reconcile_track_detections
from review_session_schema import (
    BumperOverrideAnnotation,
    MatchReviewSession,
    ReviewJobStatus,
)
from review_session_store import export_reconciled_scouting_records
from scouting_sync_engine import ScoutingSyncEngine, StatboticsEPA


def compute_calibration_preview(
    request: CalibrationPreviewRequest,
) -> CalibrationPreviewResponse:
    """Solves 4-point planar homography and evaluates geometric conditioning."""
    img_pts = [p.image_pt.as_tuple() for p in request.calibration.point_pairs]
    field_pts = [p.field_pt.as_tuple() for p in request.calibration.point_pairs]

    homography = FieldHomography.from_four_points(img_pts, field_pts)
    quality = evaluate_homography_quality(homography.H, img_pts, field_pts)

    return CalibrationPreviewResponse(
        session_id=request.session_id,
        homography_matrix_3x3=[[float(val) for val in row] for row in homography.H.tolist()],
        quality=quality,
        accepted=quality.is_well_conditioned,
    )


def slice_frame_detections(
    request: FrameInspectionSliceRequest,
    detections: Sequence[BumperDetection],
    report: Optional[ReconciliationReport] = None,
) -> List[Dict[str, object]]:
    """Returns a sorted frame-window slice of detections with optional track resolution."""
    if request.session_id.strip() == "":
        raise ValueError("session_id must be non-empty")

    resolved_by_track = (
        {track.track_id: track for track in report.tracks} if report is not None else {}
    )

    sliced: List[Dict[str, object]] = []
    for det in sorted(detections, key=lambda d: (d.frame_idx, d.track_id)):
        if not (request.start_frame <= det.frame_idx <= request.end_frame):
            continue
        track_summary = resolved_by_track.get(det.track_id)
        resolved_team = track_summary.resolved_team if track_summary is not None else None
        if not request.include_unresolved_tracks and resolved_team is None:
            continue
        sliced.append(
            {
                "frame_idx": det.frame_idx,
                "track_id": det.track_id,
                "raw_team_ocr": det.team_number,
                "resolved_team": resolved_team,
                "alliance": (
                    track_summary.resolved_alliance.value
                    if track_summary is not None
                    else "unknown"
                ),
                "bbox": list(det.bbox),
                "confidence": round(float(det.confidence), 4),
            }
        )
    return sliced


def _merge_override_annotations(
    existing: Sequence[BumperOverrideAnnotation],
    incoming: Sequence[BumperOverrideAnnotation],
) -> List[BumperOverrideAnnotation]:
    """Merges incoming overrides into existing annotations, replacing identical spans."""
    merged: Dict[Tuple[int, int, int], BumperOverrideAnnotation] = {}
    for ov in existing:
        merged[(ov.track_id, ov.start_frame, ov.end_frame)] = ov
    for ov in incoming:
        merged[(ov.track_id, ov.start_frame, ov.end_frame)] = ov
    return sorted(merged.values(), key=lambda o: (o.track_id, o.start_frame, o.end_frame))


def apply_override_patch(
    session: MatchReviewSession,
    request: TrackletOverridePatchRequest,
    detections: Sequence[BumperDetection],
    *,
    max_stitch_gap_frames: int = 90,
) -> Tuple[TrackletOverridePatchResponse, ReconciliationReport]:
    """Applies mentor override annotations and recomputes track reconciliation."""
    if session.session_id != request.session_id:
        raise ValueError(
            f"Session ID mismatch: expected {session.session_id!r}, got {request.session_id!r}"
        )

    merged_overrides = _merge_override_annotations(
        session.bumper_overrides, request.overrides
    )
    next_status = (
        ReviewJobStatus.COMPLETED
        if request.mark_ready_for_export
        else ReviewJobStatus.TRACKING
    )
    updated_session = MatchReviewSession.model_validate(
        {
            **session.model_dump(),
            "bumper_overrides": [ov.model_dump() for ov in merged_overrides],
            "status": next_status,
        }
    )

    report = reconcile_track_detections(
        updated_session,
        detections,
        max_stitch_gap_frames=max_stitch_gap_frames,
    )
    unresolved = [t.track_id for t in report.tracks if t.resolved_team is None]

    response = TrackletOverridePatchResponse(
        session=updated_session,
        applied_override_count=len(request.overrides),
        unresolved_track_ids=unresolved,
    )
    return response, report


def build_session_export_response(
    session: MatchReviewSession,
    report: ReconciliationReport,
    sync_engine: ScoutingSyncEngine,
    *,
    tba_match_data: Optional[Dict[str, Any]] = None,
    team_cycles: Optional[Dict[int, Dict[str, Any]]] = None,
    statbotics_cache: Optional[Dict[int, StatboticsEPA]] = None,
    export_format: str = "json",
) -> SessionExportResponse:
    """Computes TBA/Statbotics correlated scouting records and wraps them for export."""
    records = export_reconciled_scouting_records(
        report,
        tba_match_data=tba_match_data,
        sync_engine=sync_engine,
        team_cycles=team_cycles,
        statbotics_cache=statbotics_cache,
    )
    serialized: List[Dict[str, object]] = [
        dict(record.model_dump()) if hasattr(record, "model_dump") else dict(vars(record))
        for record in records
    ]
    return SessionExportResponse(
        session_id=session.session_id,
        match_key=session.video.match_key,
        export_format=export_format,
        record_count=len(serialized),
        records=serialized,
    )
