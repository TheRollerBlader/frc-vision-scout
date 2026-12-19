"""HTTP REST server & persistent session registry for the FRC Video Review UI.

Wires `review_api_contract.py`, `review_api_service.py`, `review_session_store.py`,
and `review_calibration_svg.py` into a lightweight stdlib `ThreadingHTTPServer`
serving calibration previews, frame-slice inspection, mentor override patches,
SVG diagnostics, and TBA/Statbotics scouting exports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from bumper_filter import BumperDetection
from calibration_schema import HomographyCalibrationConfig
from match_schedule_stream import ScheduledMatchJob
from review_api_contract import (
    CalibrationPreviewRequest,
    CalibrationPreviewResponse,
    FrameInspectionSliceRequest,
    ReviewApiHealthResponse,
    SessionExportResponse,
    TrackletOverridePatchRequest,
    TrackletOverridePatchResponse,
    build_api_route_manifest,
)
from review_api_service import (
    apply_override_patch,
    build_session_export_response,
    compute_calibration_preview,
    slice_frame_detections,
)
from review_calibration_svg import render_calibration_preview_svg
from review_reconciler import ReconciliationReport, reconcile_track_detections
from review_session_schema import MatchReviewSession, ReviewJobStatus
from review_session_store import (
    load_session_json,
    save_session_json,
    seed_review_session_from_job,
)
from scouting_sync_engine import ScoutingSyncEngine, StatboticsEPA


class SessionNotFoundError(KeyError):
    """Raised when a requested review session_id is not registered."""


@dataclass
class RegisteredSessionState:
    """In-memory runtime bundle for an active FRC match review session."""

    session: MatchReviewSession
    detections: List[BumperDetection] = field(default_factory=list)
    report: Optional[ReconciliationReport] = None
    calibration: Optional[HomographyCalibrationConfig] = None
    last_preview: Optional[CalibrationPreviewResponse] = None
    last_sliced_detections: List[Dict[str, object]] = field(default_factory=list)
    tba_match_data: Optional[Dict[str, Any]] = None
    team_cycles: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    statbotics_cache: Dict[int, StatboticsEPA] = field(default_factory=dict)


class ReviewSessionRegistry:
    """Thread-safe coordinator managing review sessions, disk persistence, and API dispatch."""

    def __init__(
        self,
        *,
        storage_dir: Optional[Path] = None,
        sync_engine: Optional[ScoutingSyncEngine] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, RegisteredSessionState] = {}
        self._storage_dir = storage_dir
        self._sync_engine = sync_engine or ScoutingSyncEngine()

        if self._storage_dir is not None and self._storage_dir.exists():
            for file_path in sorted(self._storage_dir.glob("*.json")):
                session = load_session_json(file_path)
                self._sessions[session.session_id] = RegisteredSessionState(session=session)

    def _persist_session(self, session: MatchReviewSession) -> None:
        if self._storage_dir is None:
            return
        save_session_json(session, self._storage_dir / f"{session.session_id}.json")

    def register_session(
        self,
        session: MatchReviewSession,
        *,
        detections: Optional[Sequence[BumperDetection]] = None,
        tba_match_data: Optional[Dict[str, Any]] = None,
        team_cycles: Optional[Dict[int, Dict[str, Any]]] = None,
        statbotics_cache: Optional[Dict[int, StatboticsEPA]] = None,
    ) -> MatchReviewSession:
        """Registers or updates a review session and optionally reconciles initial detections."""
        with self._lock:
            det_list = list(detections or [])
            report = (
                reconcile_track_detections(session, det_list) if det_list else None
            )
            self._sessions[session.session_id] = RegisteredSessionState(
                session=session,
                detections=det_list,
                report=report,
                calibration=session.calibration,
                tba_match_data=tba_match_data,
                team_cycles=dict(team_cycles or {}),
                statbotics_cache=dict(statbotics_cache or {}),
            )
            self._persist_session(session)
            return session

    def seed_from_scheduled_job(
        self,
        job: ScheduledMatchJob,
        video_uri: str,
        *,
        detections: Optional[Sequence[BumperDetection]] = None,
        tba_match_data: Optional[Dict[str, Any]] = None,
        team_cycles: Optional[Dict[int, Dict[str, Any]]] = None,
        statbotics_cache: Optional[Dict[int, StatboticsEPA]] = None,
    ) -> MatchReviewSession:
        """Creates and registers a review session from a TBA ScheduledMatchJob."""
        session = seed_review_session_from_job(job, video_uri)
        return self.register_session(
            session,
            detections=detections,
            tba_match_data=tba_match_data,
            team_cycles=team_cycles,
            statbotics_cache=statbotics_cache,
        )

    def get_session(self, session_id: str) -> MatchReviewSession:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                raise SessionNotFoundError(session_id)
            return state.session

    def health(self) -> ReviewApiHealthResponse:
        with self._lock:
            has_ready = any(
                s.session.status == ReviewJobStatus.COMPLETED
                for s in self._sessions.values()
            )
            status = (
                ReviewJobStatus.COMPLETED
                if has_ready
                else ReviewJobStatus.AWAITING_CALIBRATION
            )
            return ReviewApiHealthResponse(
                status=status,
                active_sessions=len(self._sessions),
                routes=build_api_route_manifest(),
            )

    def preview_calibration(
        self, request: CalibrationPreviewRequest
    ) -> CalibrationPreviewResponse:
        preview = compute_calibration_preview(request)
        with self._lock:
            state = self._sessions.get(request.session_id)
            if state is not None:
                state.calibration = request.calibration
                state.last_preview = preview
                updated_session = state.session.model_copy(
                    update={"calibration": request.calibration}
                )
                state.session = updated_session
                self._persist_session(updated_session)
        return preview

    def slice_frames(
        self, request: FrameInspectionSliceRequest
    ) -> Dict[str, object]:
        with self._lock:
            state = self._sessions.get(request.session_id)
            if state is None:
                raise SessionNotFoundError(request.session_id)
            if state.report is None and state.detections:
                state.report = reconcile_track_detections(state.session, state.detections)
            sliced = slice_frame_detections(request, state.detections, state.report)
            state.last_sliced_detections = sliced
            return {
                "session": state.session.model_dump(mode="json"),
                "start_frame": request.start_frame,
                "end_frame": request.end_frame,
                "detection_count": len(sliced),
                "detections": sliced,
            }

    def patch_overrides(
        self, request: TrackletOverridePatchRequest
    ) -> TrackletOverridePatchResponse:
        with self._lock:
            state = self._sessions.get(request.session_id)
            if state is None:
                raise SessionNotFoundError(request.session_id)
            response, report = apply_override_patch(
                state.session, request, state.detections
            )
            state.session = response.session
            state.report = report
            self._persist_session(response.session)
            return response

    def export_session(
        self, session_id: str, *, export_format: str = "json"
    ) -> SessionExportResponse:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                raise SessionNotFoundError(session_id)
            report = state.report or reconcile_track_detections(
                state.session, state.detections
            )
            state.report = report
            return build_session_export_response(
                state.session,
                report,
                self._sync_engine,
                tba_match_data=state.tba_match_data,
                team_cycles=state.team_cycles,
                statbotics_cache=state.statbotics_cache,
                export_format=export_format,
            )

    def render_calibration_svg(self, session_id: str) -> str:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                raise SessionNotFoundError(session_id)
            if state.calibration is None or state.last_preview is None:
                raise ValueError(
                    f"Session {session_id!r} has no computed calibration preview yet"
                )
            return render_calibration_preview_svg(
                state.calibration,
                state.last_preview,
                sliced_detections=state.last_sliced_detections,
            )


def _make_handler(registry: ReviewSessionRegistry) -> type[BaseHTTPRequestHandler]:
    class _ReviewRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_svg(self, svg_text: str) -> None:
            body = svg_text.encode("utf-8")
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> Dict[str, Any]:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Request body must be a JSON object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"

            if path == "/api/v1/review/health":
                self._send_json(HTTPStatus.OK, registry.health().model_dump(mode="json"))
                return

            parts = path.strip("/").split("/")
            # /api/v1/review/sessions/{session_id}/export
            if (
                len(parts) == 6
                and parts[:4] == ["api", "v1", "review", "sessions"]
                and parts[5] == "export"
            ):
                session_id = parts[4]
                qs = parse_qs(parsed.query)
                fmt = qs.get("format", ["json"])[0]
                try:
                    resp = registry.export_session(session_id, export_format=fmt)
                    self._send_json(HTTPStatus.OK, resp.model_dump(mode="json"))
                except SessionNotFoundError:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown session: {session_id}"})
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                return

            # /api/v1/review/sessions/{session_id}/calibration/svg
            if (
                len(parts) == 7
                and parts[:4] == ["api", "v1", "review", "sessions"]
                and parts[5:] == ["calibration", "svg"]
            ):
                session_id = parts[4]
                try:
                    self._send_svg(registry.render_calibration_svg(session_id))
                except SessionNotFoundError:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown session: {session_id}"})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            try:
                body = self._read_json_body()
                if path == "/api/v1/review/calibration/preview":
                    req = CalibrationPreviewRequest.model_validate(body)
                    resp = registry.preview_calibration(req)
                    self._send_json(HTTPStatus.OK, resp.model_dump(mode="json"))
                    return
                if path == "/api/v1/review/frames/slice":
                    slice_req = FrameInspectionSliceRequest.model_validate(body)
                    self._send_json(HTTPStatus.OK, registry.slice_frames(slice_req))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
            except SessionNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown session: {exc}"})
            except ValidationError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_PATCH(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path != "/api/v1/review/overrides":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
                return
            try:
                body = self._read_json_body()
                req = TrackletOverridePatchRequest.model_validate(body)
                resp = registry.patch_overrides(req)
                self._send_json(HTTPStatus.OK, resp.model_dump(mode="json"))
            except SessionNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown session: {exc}"})
            except ValidationError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return _ReviewRequestHandler


class ReviewHttpServer:
    """Lifecycle wrapper around ThreadingHTTPServer serving the FRC Review REST API."""

    def __init__(
        self,
        registry: ReviewSessionRegistry,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.registry = registry
        self._httpd = ThreadingHTTPServer((host, port), _make_handler(registry))
        raw_host, raw_port = self._httpd.server_address[:2]
        self.host: str = raw_host.decode("utf-8") if isinstance(raw_host, bytes) else str(raw_host)
        self.port: int = int(raw_port)
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "ReviewHttpServer":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
