"""Unit tests for FRC video review session & batch queue Pydantic schemas."""

import pytest
from pydantic import ValidationError

from calibration_schema import (
    CalibrationPointPair,
    HomographyCalibrationConfig,
    Point2D,
)
from review_session_schema import (
    AllianceColor,
    BatchQueueJobReceipt,
    BatchQueueJobRequest,
    BumperOverrideAnnotation,
    MatchReviewSession,
    ReviewJobStatus,
    VideoSourceMetadata,
)


def _sample_video() -> VideoSourceMetadata:
    return VideoSourceMetadata(
        match_key="2026txda_qm14",
        video_uri="s3://frc-scout/2026txda_qm14.mp4",
        fps=60.0,
        total_frames=9000,
        width_px=1920,
        height_px=1080,
    )


def _sample_calibration() -> HomographyCalibrationConfig:
    return HomographyCalibrationConfig(
        camera_id="cam_overhead_blue",
        image_resolution=(1920, 1080),
        point_pairs=[
            CalibrationPointPair(image_pt=Point2D(x=100, y=100), field_pt=Point2D(x=0.0, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1800, y=100), field_pt=Point2D(x=16.54, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1800, y=950), field_pt=Point2D(x=16.54, y=8.21)),
            CalibrationPointPair(image_pt=Point2D(x=100, y=950), field_pt=Point2D(x=0.0, y=8.21)),
        ],
    )


def test_match_review_session_roundtrip() -> None:
    session = MatchReviewSession(
        session_id="rev-2026txda-qm14",
        video=_sample_video(),
        calibration=_sample_calibration(),
        bumper_overrides=[
            BumperOverrideAnnotation(
                track_id=3,
                start_frame=120,
                end_frame=480,
                team_number=254,
                alliance=AllianceColor.BLUE,
                reviewer_note="Occluded behind reef",
            )
        ],
        status=ReviewJobStatus.QUEUED,
        review_timestamps_sec=[45.0, 12.5],
    )
    assert session.video.duration_seconds == pytest.approx(150.0)
    assert session.review_timestamps_sec == [12.5, 45.0]

    req = BatchQueueJobRequest(event_key="2026txda", sessions=[session], sample_stride=3)
    receipt = BatchQueueJobReceipt(
        job_id="batch-001",
        event_key=req.event_key,
        queued_match_count=len(req.sessions),
    )
    assert receipt.status == ReviewJobStatus.QUEUED
    assert receipt.queued_match_count == 1


def test_rejects_override_out_of_video_bounds() -> None:
    with pytest.raises(ValidationError, match="exceeds total_frames"):
        MatchReviewSession(
            session_id="rev-bad-frame",
            video=_sample_video(),
            bumper_overrides=[
                BumperOverrideAnnotation(
                    track_id=1,
                    start_frame=100,
                    end_frame=9005,
                    team_number=118,
                    alliance=AllianceColor.RED,
                )
            ],
        )


def test_rejects_inverted_override_span_and_negative_timestamp() -> None:
    with pytest.raises(ValidationError, match="end_frame must be >= start_frame"):
        BumperOverrideAnnotation(
            track_id=2,
            start_frame=500,
            end_frame=400,
            team_number=1678,
            alliance=AllianceColor.BLUE,
        )

    with pytest.raises(ValidationError, match="non-negative"):
        MatchReviewSession(
            session_id="rev-neg-ts",
            video=_sample_video(),
            review_timestamps_sec=[-1.5],
        )
