"""Unit tests for FRC video review API core computation handlers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation" / "code_snapshot"))

import pytest

from bumper_filter import BumperDetection
from calibration_schema import CalibrationPointPair, HomographyCalibrationConfig, Point2D
from review_api_contract import (
    CalibrationPreviewRequest,
    FrameInspectionSliceRequest,
    TrackletOverridePatchRequest,
)
from review_api_service import (
    apply_override_patch,
    build_session_export_response,
    compute_calibration_preview,
    slice_frame_detections,
)
from review_session_schema import (
    AllianceColor,
    BumperOverrideAnnotation,
    MatchReviewSession,
    ReviewJobStatus,
    VideoSourceMetadata,
)
from scouting_sync_engine import ScoutingSyncEngine


def _make_session() -> MatchReviewSession:
    return MatchReviewSession(
        session_id="rev_2026txda_qm12",
        video=VideoSourceMetadata(
            match_key="2026txda_qm12",
            video_uri="file:///matches/qm12.mp4",
            fps=30.0,
            total_frames=4500,
            width_px=1920,
            height_px=1080,
        ),
    )


def test_compute_calibration_preview_solves_well_conditioned_homography():
    cfg = HomographyCalibrationConfig(
        camera_id="cam_blue",
        image_resolution=(1920, 1080),
        point_pairs=[
            CalibrationPointPair(image_pt=Point2D(x=100, y=100), field_pt=Point2D(x=0.0, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1754, y=100), field_pt=Point2D(x=16.54, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1754, y=921), field_pt=Point2D(x=16.54, y=8.21)),
            CalibrationPointPair(image_pt=Point2D(x=100, y=921), field_pt=Point2D(x=0.0, y=8.21)),
        ],
    )
    resp = compute_calibration_preview(
        CalibrationPreviewRequest(session_id="rev_2026txda_qm12", calibration=cfg)
    )
    assert resp.accepted is True
    assert resp.quality.is_well_conditioned is True
    assert resp.quality.max_reprojection_error_px < 1e-4
    assert len(resp.homography_matrix_3x3) == 3


def test_apply_override_patch_slice_and_export_pipeline():
    session = _make_session()
    detections = [
        BumperDetection(
            frame_idx=10, track_id=1, team_number=9999, confidence=0.3, bbox=(0.1, 0.1, 0.2, 0.2)
        ),
        BumperDetection(
            frame_idx=20, track_id=1, team_number=9999, confidence=0.4, bbox=(0.12, 0.1, 0.22, 0.2)
        ),
        BumperDetection(
            frame_idx=30, track_id=2, team_number=8888, confidence=0.2, bbox=(0.6, 0.4, 0.7, 0.5)
        ),
    ]

    patch_req = TrackletOverridePatchRequest(
        session_id=session.session_id,
        overrides=[
            BumperOverrideAnnotation(
                track_id=1,
                team_number=5411,
                alliance=AllianceColor.BLUE,
                start_frame=0,
                end_frame=40,
            )
        ],
        mark_ready_for_export=True,
    )
    patch_resp, report = apply_override_patch(session, patch_req, detections)
    assert patch_resp.applied_override_count == 1
    assert patch_resp.session.status == ReviewJobStatus.COMPLETED
    assert patch_resp.unresolved_track_ids == [2]

    resolved_slice = slice_frame_detections(
        FrameInspectionSliceRequest(
            session_id=session.session_id,
            start_frame=10,
            end_frame=35,
            include_unresolved_tracks=False,
        ),
        detections,
        report=report,
    )
    assert len(resolved_slice) == 2
    assert all(row["resolved_team"] == 5411 for row in resolved_slice)

    export_resp = build_session_export_response(
        patch_resp.session,
        report,
        ScoutingSyncEngine(),
        team_cycles={5411: {"auto_cycles": 2, "teleop_cycles": 6}},
    )
    assert export_resp.record_count == 1
    assert export_resp.records[0]["team_number"] == 5411


def test_apply_override_patch_rejects_mismatched_session_id():
    session = _make_session()
    bad_req = TrackletOverridePatchRequest(
        session_id="rev_other_session",
        overrides=[
            BumperOverrideAnnotation(
                track_id=1,
                team_number=5411,
                alliance=AllianceColor.BLUE,
                start_frame=0,
                end_frame=10,
            )
        ],
    )
    with pytest.raises(ValueError, match="Session ID mismatch"):
        apply_override_patch(session, bad_req, [])
