"""End-to-end HTTP integration tests for the FRC Video Review & Calibration server."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation" / "code_snapshot"))

from bumper_filter import BumperDetection
from calibration_schema import CalibrationPointPair, HomographyCalibrationConfig, Point2D
from match_schedule_stream import ScheduledMatchJob
from review_http_server import ReviewHttpServer, ReviewSessionRegistry
from review_session_schema import ReviewJobStatus
from scouting_sync_engine import StatboticsEPA


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
) -> Tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except HTTPError as err:
        return err.code, err.read().decode("utf-8")


def _sample_calibration() -> HomographyCalibrationConfig:
    return HomographyCalibrationConfig(
        camera_id="field_cam_north",
        image_resolution=(1920, 1080),
        point_pairs=[
            CalibrationPointPair(image_pt=Point2D(x=200.0, y=200.0), field_pt=Point2D(x=0.0, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1600.0, y=200.0), field_pt=Point2D(x=16.54, y=0.0)),
            CalibrationPointPair(image_pt=Point2D(x=1600.0, y=900.0), field_pt=Point2D(x=16.54, y=8.21)),
            CalibrationPointPair(image_pt=Point2D(x=200.0, y=900.0), field_pt=Point2D(x=0.0, y=8.21)),
        ],
    )


def test_review_http_server_full_workflow_and_persistence(tmp_path: Path) -> None:
    registry = ReviewSessionRegistry(storage_dir=tmp_path)
    job = ScheduledMatchJob(
        event_key="2026txda",
        match_key="2026txda_qm14",
        comp_level="qm",
        match_number=14,
        scheduled_time=1774000000,
        red_teams=[254, 1678, 118],
        blue_teams=[148, 2056, 3310],
    )
    detections = [
        BumperDetection(frame_idx=10, track_id=1, team_number=254, confidence=0.92, bbox=(0.2, 0.3, 0.3, 0.45)),
        BumperDetection(frame_idx=12, track_id=2, team_number=0, confidence=0.45, bbox=(0.55, 0.4, 0.65, 0.55)),
    ]
    tba_match = {
        "key": "2026txda_qm14",
        "alliances": {
            "red": {"team_keys": ["frc254", "frc1678", "frc118"], "score": 95},
            "blue": {"team_keys": ["frc148", "frc2056", "frc3310"], "score": 82},
        },
    }
    registry.seed_from_scheduled_job(
        job,
        "file:///matches/2026txda_qm14.mp4",
        detections=detections,
        tba_match_data=tba_match,
        team_cycles={254: {"auto_cycles": 3, "teleop_cycles": 6}, 148: {"auto_cycles": 2, "teleop_cycles": 5}},
        statbotics_cache={
            254: StatboticsEPA(
                team_number=254,
                year=2026,
                epa_total=62.5,
                epa_auto=18.0,
                epa_teleop=34.5,
                epa_endgame=10.0,
                winrate=0.84,
            )
        },
    )

    with ReviewHttpServer(registry) as server:
        code, health_raw = _http_request(f"{server.base_url}/api/v1/review/health")
        assert code == 200
        health = json.loads(health_raw)
        assert health["active_sessions"] == 1
        assert len(health["routes"]) == 5

        code, preview_raw = _http_request(
            f"{server.base_url}/api/v1/review/calibration/preview",
            method="POST",
            payload={
                "session_id": "rev_2026txda_qm14",
                "calibration": _sample_calibration().model_dump(mode="json"),
            },
        )
        assert code == 200
        preview = json.loads(preview_raw)
        assert preview["accepted"] is True

        code, slice_raw = _http_request(
            f"{server.base_url}/api/v1/review/frames/slice",
            method="POST",
            payload={
                "session_id": "rev_2026txda_qm14",
                "start_frame": 10,
                "end_frame": 15,
                "include_unresolved_tracks": True,
            },
        )
        assert code == 200
        sliced = json.loads(slice_raw)
        assert sliced["detection_count"] == 2

        code, svg_raw = _http_request(
            f"{server.base_url}/api/v1/review/sessions/rev_2026txda_qm14/calibration/svg"
        )
        assert code == 200
        assert "<svg" in svg_raw
        assert "254" in svg_raw

        code, patch_raw = _http_request(
            f"{server.base_url}/api/v1/review/overrides",
            method="PATCH",
            payload={
                "session_id": "rev_2026txda_qm14",
                "overrides": [
                    {
                        "track_id": 2,
                        "start_frame": 0,
                        "end_frame": 100,
                        "team_number": 148,
                        "alliance": "blue",
                        "author": "mentor_alex",
                    }
                ],
                "mark_ready_for_export": True,
            },
        )
        assert code == 200
        patched = json.loads(patch_raw)
        assert patched["unresolved_track_ids"] == []
        assert patched["session"]["status"] == ReviewJobStatus.COMPLETED.value

        code, export_raw = _http_request(
            f"{server.base_url}/api/v1/review/sessions/rev_2026txda_qm14/export"
        )
        assert code == 200
        exported = json.loads(export_raw)
        assert exported["record_count"] == 2
        teams = {rec["team_number"]: rec for rec in exported["records"]}
        assert teams[254]["detected_auto_cycles"] == 3
        assert teams[148]["alliance"] == "blue"

    reloaded = ReviewSessionRegistry(storage_dir=tmp_path)
    assert reloaded.get_session("rev_2026txda_qm14").status == ReviewJobStatus.COMPLETED


def test_review_http_server_error_responses() -> None:
    registry = ReviewSessionRegistry()
    with ReviewHttpServer(registry) as server:
        code, _ = _http_request(f"{server.base_url}/api/v1/review/sessions/missing/export")
        assert code == 404

        code, _ = _http_request(
            f"{server.base_url}/api/v1/review/frames/slice",
            method="POST",
            payload={"session_id": "missing", "start_frame": 10, "end_frame": 5},
        )
        assert code == 422
