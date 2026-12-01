"""Unit tests for review_reconciler override reconciliation and tracklet stitching."""

from bumper_filter import BumperDetection
from review_reconciler import reconcile_track_detections
from review_session_schema import (
    AllianceColor,
    BumperOverrideAnnotation,
    MatchReviewSession,
    VideoSourceMetadata,
)


def _make_session(overrides: list[BumperOverrideAnnotation]) -> MatchReviewSession:
    return MatchReviewSession(
        session_id="sess_2026txda_qm14",
        video=VideoSourceMetadata(
            match_key="2026txda_qm14",
            video_uri="s3://frc-scout/2026txda_qm14.mp4",
            fps=60.0,
            total_frames=5000,
            width_px=1920,
            height_px=1080,
        ),
        bumper_overrides=overrides,
    )


def _det(frame_idx: int, track_id: int, team_number: int, conf: float) -> BumperDetection:
    return BumperDetection(
        frame_idx=frame_idx,
        track_id=track_id,
        team_number=team_number,
        confidence=conf,
        bbox=(0.1, 0.2, 0.3, 0.4),
    )


def test_override_replaces_noisy_ocr_and_detects_stitch_candidate() -> None:
    session = _make_session(
        overrides=[
            BumperOverrideAnnotation(
                track_id=1,
                start_frame=10,
                end_frame=30,
                team_number=254,
                alliance=AllianceColor.BLUE,
                reviewer_note="Motion-blurred intake spin",
            )
        ]
    )

    detections = [
        # Track 1 has noisy misreads inside frames 10..30 rescued by override
        _det(10, 1, 255, 0.72),
        _det(15, 1, 854, 0.65),
        _det(20, 1, 254, 0.70),
        # Track 2 re-acquires team 254 after a 40-frame occlusion gap
        _det(60, 2, 254, 0.91),
        _det(65, 2, 254, 0.89),
    ]

    report = reconcile_track_detections(session, detections, max_stitch_gap_frames=60)
    assert report.match_key == "2026txda_qm14"
    assert report.resolved_track_count == 2
    assert report.override_coverage_ratio == 0.6

    track1 = report.tracks[0]
    assert track1.resolved_team == 254
    assert track1.resolved_alliance == AllianceColor.BLUE
    assert track1.overridden_detections == 3

    assert len(report.merge_candidates) == 1
    merge = report.merge_candidates[0]
    assert merge.earlier_track_id == 1
    assert merge.later_track_id == 2
    assert merge.team_number == 254
    assert merge.frame_gap == 40


def test_no_stitch_candidate_when_gap_exceeds_limit_or_tracks_overlap() -> None:
    session = _make_session(overrides=[])
    detections = [
        _det(10, 1, 1678, 0.90),
        _det(20, 1, 1678, 0.92),
        # Overlapping frame 20 -> not a sequential stitch
        _det(20, 2, 1678, 0.88),
        _det(25, 2, 1678, 0.85),
        # Too far away (> 50 frames)
        _det(120, 3, 1678, 0.95),
    ]

    report = reconcile_track_detections(session, detections, max_stitch_gap_frames=50)
    assert report.resolved_track_count == 3
    assert report.merge_candidates == ()
