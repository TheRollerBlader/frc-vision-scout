"""Boundary-condition and mock-fixture tests for FRC video review reconciliation and persistence."""

from pathlib import Path
import sys

from pydantic import ValidationError
import pytest

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "validation" / "code_snapshot"
if str(SNAPSHOT_DIR) not in sys.path:
    sys.path.insert(0, str(SNAPSHOT_DIR))

from bumper_filter import BumperDetection  # noqa: E402
from match_schedule_stream import ScheduledMatchJob  # noqa: E402
from review_reconciler import reconcile_track_detections  # noqa: E402
from review_session_schema import (  # noqa: E402
    AllianceColor,
    BumperOverrideAnnotation,
    MatchReviewSession,
    VideoSourceMetadata,
)
from review_session_store import (  # noqa: E402
    export_reconciled_scouting_records,
    load_session_json,
    seed_review_session_from_job,
)
from scouting_sync_engine import ScoutingSyncEngine  # noqa: E402


def _make_session(overrides: list[BumperOverrideAnnotation] | None = None) -> MatchReviewSession:
    return MatchReviewSession(
        session_id="sess_2026txda_qm22",
        video=VideoSourceMetadata(
            match_key="2026txda_qm22",
            video_uri="s3://frc-scout/2026txda_qm22.mp4",
            fps=60.0,
            total_frames=5400,
            width_px=1920,
            height_px=1080,
        ),
        bumper_overrides=overrides or [],
    )


def test_reconcile_handles_empty_detections_and_rejects_negative_stitch_gap() -> None:
    session = _make_session()
    empty_report = reconcile_track_detections(session, [])
    assert empty_report.tracks == ()
    assert empty_report.merge_candidates == ()
    assert empty_report.override_coverage_ratio == 0.0
    assert empty_report.resolved_track_count == 0

    with pytest.raises(ValueError, match="max_stitch_gap_frames"):
        reconcile_track_detections(session, [], max_stitch_gap_frames=-1)


def test_reconcile_boundary_stitch_gap_and_unresolved_low_confidence_tracks() -> None:
    session = _make_session()
    detections = [
        # Track 1: strong team 148 ending at frame 20
        BumperDetection(frame_idx=10, track_id=1, team_number=148, confidence=0.92, bbox=(0.1, 0.1, 0.2, 0.2)),
        BumperDetection(frame_idx=20, track_id=1, team_number=148, confidence=0.94, bbox=(0.1, 0.1, 0.2, 0.2)),
        # Track 2: starts at frame 21 (exact gap = 1)
        BumperDetection(frame_idx=21, track_id=2, team_number=148, confidence=0.90, bbox=(0.2, 0.2, 0.3, 0.3)),
        # Track 3: below min_confidence threshold -> unresolved (None)
        BumperDetection(frame_idx=30, track_id=3, team_number=9999, confidence=0.20, bbox=(0.4, 0.4, 0.5, 0.5)),
    ]

    no_gap_report = reconcile_track_detections(session, detections, max_stitch_gap_frames=0)
    assert no_gap_report.merge_candidates == ()
    assert no_gap_report.resolved_track_count == 2

    exact_gap_report = reconcile_track_detections(session, detections, max_stitch_gap_frames=1)
    assert len(exact_gap_report.merge_candidates) == 1
    assert exact_gap_report.merge_candidates[0].frame_gap == 1
    unresolved = [t for t in exact_gap_report.tracks if t.track_id == 3][0]
    assert unresolved.resolved_team is None
    assert unresolved.resolved_alliance == AllianceColor.UNKNOWN


def test_export_scouting_records_picks_highest_confidence_track_and_skips_unresolved(tmp_path: Path) -> None:
    session = _make_session(
        overrides=[
            BumperOverrideAnnotation(
                track_id=2,
                start_frame=40,
                end_frame=60,
                team_number=5411,
                alliance=AllianceColor.BLUE,
            )
        ]
    )
    detections = [
        # Track 1: lower confidence for 5411
        BumperDetection(frame_idx=10, track_id=1, team_number=5411, confidence=0.65, bbox=(0.1, 0.1, 0.2, 0.2)),
        # Track 2: overridden to confidence 1.0 and BLUE alliance
        BumperDetection(frame_idx=50, track_id=2, team_number=1111, confidence=0.55, bbox=(0.2, 0.2, 0.3, 0.3)),
        # Track 3: unresolved low confidence
        BumperDetection(frame_idx=70, track_id=3, team_number=3310, confidence=0.10, bbox=(0.3, 0.3, 0.4, 0.4)),
    ]
    report = reconcile_track_detections(session, detections)

    sync_engine = ScoutingSyncEngine(cache_dir=tmp_path / "cache", enable_cache=False)
    tba_match = {
        "alliances": {
            "red": {"score": 100, "team_keys": ["frc118", "frc148", "frc254"]},
            "blue": {"score": 115, "team_keys": ["frc5411", "frc3310", "frc6328"]},
        }
    }
    records = export_reconciled_scouting_records(
        report,
        tba_match,
        sync_engine,
        team_cycles={5411: {"auto_cycles": 2, "teleop_cycles": 5}},
    )
    assert len(records) == 1
    assert records[0].team_number == 5411
    assert records[0].alliance == "blue"
    assert records[0].official_alliance_score == 115


def test_seed_session_pads_short_id_and_load_rejects_corrupt_json(tmp_path: Path) -> None:
    job = ScheduledMatchJob(
        match_key="2026txda_qm1",
        event_key="2026txda",
        match_number=1,
        comp_level="qm",
        red_teams=(5411, 148, 254),
        blue_teams=(118, 3310, 6328),
        scheduled_time=1773500000,
    )
    seeded = seed_review_session_from_job(job, video_uri="/tmp/qm1.mp4", session_id="ab")
    assert seeded.session_id == "rev_ab"

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text('{"session_id": "x"}', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_session_json(corrupt)
