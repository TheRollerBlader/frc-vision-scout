"""Unit tests for the FRC Video Review & Calibration API boundary contracts."""

import pytest
from pydantic import ValidationError

from calibration_schema import (
    CalibrationPointPair,
    HomographyCalibrationConfig,
    HomographyQualityMetrics,
    Point2D,
)
from review_api_contract import (
    CalibrationPreviewRequest,
    CalibrationPreviewResponse,
    FrameInspectionSliceRequest,
    ReviewApiHealthResponse,
    SessionExportResponse,
    TrackletOverridePatchRequest,
    build_api_route_manifest,
)
from review_session_schema import AllianceColor, BumperOverrideAnnotation


def _sample_calibration() -> HomographyCalibrationConfig:
    return HomographyCalibrationConfig(
        camera_id="cam_red_alliance",
        image_resolution=(1920, 1080),
        point_pairs=[
            CalibrationPointPair(image_pt=Point2D(x=120, y=90), field_pt=Point2D(x=0.0, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1800, y=90), field_pt=Point2D(x=16.54, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1800, y=960), field_pt=Point2D(x=16.54, y=8.21)),
            CalibrationPointPair(image_pt=Point2D(x=120, y=960), field_pt=Point2D(x=0.0, y=8.21)),
        ],
    )


def test_calibration_preview_request_and_response() -> None:
    req = CalibrationPreviewRequest(session_id="rev-2026txda-qm1", calibration=_sample_calibration())
    resp = CalibrationPreviewResponse(
        session_id=req.session_id,
        homography_matrix_3x3=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        quality=HomographyQualityMetrics(
            condition_number=12.4,
            max_reprojection_error_px=1.8,
            mean_reprojection_error_px=0.9,
            is_well_conditioned=True,
            recommendation="Calibration geometry is well-conditioned.",
        ),
        accepted=True,
    )
    assert resp.accepted is True
    assert len(resp.homography_matrix_3x3) == 3

    with pytest.raises(ValidationError):
        CalibrationPreviewResponse(
            session_id=req.session_id,
            homography_matrix_3x3=[[1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            quality=resp.quality,
            accepted=False,
        )


def test_frame_inspection_slice_window_bounds() -> None:
    valid = FrameInspectionSliceRequest(session_id="rev-001", start_frame=0, end_frame=600)
    assert valid.end_frame - valid.start_frame == 600

    with pytest.raises(ValidationError):
        FrameInspectionSliceRequest(session_id="rev-001", start_frame=100, end_frame=50)

    with pytest.raises(ValidationError):
        FrameInspectionSliceRequest(session_id="rev-001", start_frame=0, end_frame=2000)


def test_override_patch_export_and_route_manifest() -> None:
    patch_req = TrackletOverridePatchRequest(
        session_id="rev-001",
        overrides=[
            BumperOverrideAnnotation(
                track_id=2,
                start_frame=10,
                end_frame=120,
                team_number=5411,
                alliance=AllianceColor.RED,
            )
        ],
        mark_ready_for_export=True,
    )
    assert patch_req.overrides[0].team_number == 5411

    export_resp = SessionExportResponse(
        session_id="rev-001",
        match_key="2026txda_qm1",
        export_format="tba_sheet",
        record_count=1,
        records=[{"team_number": 5411, "alliance": "red"}],
    )
    assert export_resp.record_count == 1

    manifest = build_api_route_manifest()
    health = ReviewApiHealthResponse(active_sessions=2, routes=manifest)
    assert len(health.routes) == 5
    assert {r.path for r in health.routes} >= {
        "/api/v1/review/calibration/preview",
        "/api/v1/review/overrides",
    }
