"""Unit tests for the FRC Homography Calibration & Frame Slice SVG visualizer."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation" / "code_snapshot"))

from bumper_filter import BumperDetection
from calibration_schema import CalibrationPointPair, HomographyCalibrationConfig, Point2D
from review_api_contract import CalibrationPreviewRequest, FrameInspectionSliceRequest
from review_api_service import compute_calibration_preview, slice_frame_detections
from review_calibration_svg import (
    map_field_to_panel,
    map_pixel_to_panel,
    render_calibration_preview_svg,
)


def _sample_calibration() -> HomographyCalibrationConfig:
    return HomographyCalibrationConfig(
        camera_id="cam_driver_blue",
        image_resolution=(1920, 1080),
        point_pairs=[
            CalibrationPointPair(
                image_pt=Point2D(x=120, y=140),
                field_pt=Point2D(x=0.0, y=0.0),
                landmark_name="Blue Corner",
            ),
            CalibrationPointPair(
                image_pt=Point2D(x=1780, y=140),
                field_pt=Point2D(x=16.54, y=0.0),
                landmark_name="Red Corner",
            ),
            CalibrationPointPair(
                image_pt=Point2D(x=1780, y=940),
                field_pt=Point2D(x=16.54, y=8.21),
                landmark_name="Red Far",
            ),
            CalibrationPointPair(
                image_pt=Point2D(x=120, y=940),
                field_pt=Point2D(x=0.0, y=8.21),
                landmark_name="Blue Far",
            ),
        ],
    )


def test_coordinate_mappers_clamp_to_panel_bounds():
    panel = (24.0, 60.0, 400.0, 260.0)
    assert map_pixel_to_panel(-50.0, 2000.0, (1920, 1080), panel) == (24.0, 320.0)
    assert map_field_to_panel(8.27, 4.105, 16.54, 8.21, panel) == (224.0, 190.0)


def test_render_calibration_preview_svg_with_sliced_detections():
    cfg = _sample_calibration()
    preview = compute_calibration_preview(
        CalibrationPreviewRequest(session_id="rev_2026txda_qm18", calibration=cfg)
    )
    detections = [
        BumperDetection(frame_idx=120, track_id=1, team_number=254, bbox=(320, 410, 510, 600), confidence=0.94),
        BumperDetection(frame_idx=120, track_id=2, team_number=None, bbox=(1100, 380, 1280, 560), confidence=0.71),
    ]
    sliced = slice_frame_detections(
        FrameInspectionSliceRequest(
            session_id="rev_2026txda_qm18",
            start_frame=100,
            end_frame=140,
            include_unresolved_tracks=True,
        ),
        detections,
    )

    svg = render_calibration_preview_svg(cfg, preview, sliced_detections=sliced)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "ACCEPTED" in svg
    assert "cam_driver_blue" in svg
    assert "Blue Corner" in svg
    assert "2 sliced detection(s)" in svg
    assert "T1 (?)" in svg or "T1 #" in svg


def test_render_calibration_preview_svg_flags_recalibrate_when_unaccepted():
    cfg = _sample_calibration()
    preview = compute_calibration_preview(
        CalibrationPreviewRequest(session_id="rev_2026txda_qm19", calibration=cfg)
    )
    bad_preview = preview.model_copy(update={"accepted": False})

    svg = render_calibration_preview_svg(cfg, bad_preview)
    ET.fromstring(svg)
    assert "RECALIBRATE" in svg
    assert "0 sliced detection(s)" in svg
