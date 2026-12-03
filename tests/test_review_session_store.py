import json
from pathlib import Path
import sys

import pytest

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "validation" / "code_snapshot"
if str(SNAPSHOT_DIR) not in sys.path:
    sys.path.insert(0, str(SNAPSHOT_DIR))

from bumper_filter import BumperDetection  # noqa: E402
from match_schedule_stream import MatchScheduleStream  # noqa: E402
from review_reconciler import reconcile_track_detections  # noqa: E402
from review_session_schema import (  # noqa: E402
    AllianceColor,
    BatchQueueJobRequest,
    BumperOverrideAnnotation,
    ReviewJobStatus,
)
from review_session_store import (  # noqa: E402
    export_reconciled_scouting_records,
    load_session_json,
    save_session_json,
    seed_review_session_from_job,
    submit_batch_review_queue,
)
from scouting_sync_engine import ScoutingSyncEngine, StatboticsEPA  # noqa: E402


def _make_sample_job():
    stream = MatchScheduleStream("2026txda")
    jobs = stream.process_tba_matches(
        [
            {
                "key": "2026txda_qm14",
                "match_number": 14,
                "comp_level": "qm",
                "time": 1773500000,
                "alliances": {
                    "red": {"team_keys": ["frc5411", "frc148", "frc254"]},
                    "blue": {"team_keys": ["frc118", "frc3310", "frc6328"]},
                },
            }
        ]
    )
    return jobs[0]


def test_seed_save_and_load_review_session_roundtrip(tmp_path: Path):
    job = _make_sample_job()
    session = seed_review_session_from_job(
        job,
        video_uri="s3://frc-matches/2026txda_qm14.mp4",
        fps=60.0,
        total_frames=9000,
    )
    session.bumper_overrides.append(
        BumperOverrideAnnotation(
            track_id=3,
            start_frame=10,
            end_frame=45,
            team_number=5411,
            alliance=AllianceColor.RED,
            reviewer_note="Occluded near reef",
        )
    )

    out_path = tmp_path / "sessions" / "qm14.json"
    save_session_json(session, out_path)
    loaded = load_session_json(out_path)

    assert loaded.session_id == "rev_2026txda_qm14"
    assert loaded.video.match_key == "2026txda_qm14"
    assert loaded.video.duration_seconds == pytest.approx(150.0)
    assert loaded.bumper_overrides[0].team_number == 5411


def test_export_reconciled_scouting_records_correlates_tba_and_epa(tmp_path: Path):
    job = _make_sample_job()
    session = seed_review_session_from_job(
        job,
        video_uri="/tmp/2026txda_qm14.mp4",
        total_frames=1000,
    )
    session.bumper_overrides.append(
        BumperOverrideAnnotation(
            track_id=1,
            start_frame=0,
            end_frame=10,
            team_number=5411,
            alliance=AllianceColor.RED,
        )
    )

    detections = [
        BumperDetection(frame_idx=0, track_id=1, team_number=9999, confidence=0.45, bbox=(10, 10, 50, 50)),
        BumperDetection(frame_idx=5, track_id=1, team_number=5411, confidence=0.88, bbox=(12, 10, 52, 50)),
        BumperDetection(frame_idx=8, track_id=1, team_number=5411, confidence=0.91, bbox=(15, 12, 55, 52)),
    ]
    report = reconcile_track_detections(session, detections)

    sync_engine = ScoutingSyncEngine(cache_dir=tmp_path / "cache", enable_cache=False)
    tba_match = {
        "alliances": {
            "red": {"score": 142, "team_keys": ["frc5411", "frc148", "frc254"]},
            "blue": {"score": 128, "team_keys": ["frc118", "frc3310", "frc6328"]},
        }
    }
    epa_cache = {
        5411: StatboticsEPA(
            team_number=5411,
            year=2026,
            epa_total=41.5,
            epa_auto=12.0,
            epa_teleop=23.5,
            epa_endgame=6.0,
            winrate=0.72,
        )
    }

    records = export_reconciled_scouting_records(
        report,
        tba_match,
        sync_engine,
        team_cycles={5411: {"auto_cycles": 3, "teleop_cycles": 7}},
        statbotics_cache=epa_cache,
    )

    assert len(records) == 1
    rec = records[0]
    assert rec.team_number == 5411
    assert rec.alliance == "red"
    assert rec.official_alliance_score == 142
    assert rec.statbotics_epa == pytest.approx(41.5)
    assert rec.detected_auto_cycles == 3
    assert rec.detected_teleop_cycles == 7
    assert rec.estimated_scoring_points == pytest.approx(39.5)


def test_submit_batch_review_queue_writes_sessions_and_manifest(tmp_path: Path):
    job = _make_sample_job()
    session = seed_review_session_from_job(job, video_uri="/tmp/qm14.mp4")

    req = BatchQueueJobRequest(
        event_key="2026txda",
        sessions=[session],
        sample_stride=4,
        export_to_tba_sheet=True,
    )
    receipt = submit_batch_review_queue(req, tmp_path / "queue", job_id="batch_test_01")

    assert receipt.job_id == "batch_test_01"
    assert receipt.queued_match_count == 1
    assert receipt.status == ReviewJobStatus.QUEUED

    manifest_file = tmp_path / "queue" / "batch_test_01_manifest.json"
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["sample_stride"] == 4
    assert manifest["export_to_tba_sheet"] is True
    assert Path(manifest["session_files"][0]).is_file()
