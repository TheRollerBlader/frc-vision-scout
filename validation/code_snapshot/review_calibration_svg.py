"""Homography Calibration & Frame Detection Inspection SVG Visualizer.

Renders a dual-panel SVG diagnostic view pairing the camera image plane
(4-point calibration polygon + sliced frame robot bounding boxes) with the
calibrated 16.54m x 8.21m FRC field plane and conditioning telemetry.
"""

from __future__ import annotations

from html import escape
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from calibration_schema import HomographyCalibrationConfig
from review_api_contract import CalibrationPreviewResponse

_ALLIANCE_STROKE: Dict[str, str] = {
    "red": "#ef4444",
    "blue": "#38bdf8",
    "unknown": "#fbbf24",
}


def map_pixel_to_panel(
    px: float,
    py: float,
    image_resolution: Tuple[int, int],
    panel_rect: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Maps a camera pixel coordinate onto an SVG panel rectangle."""
    img_w = max(1, image_resolution[0])
    img_h = max(1, image_resolution[1])
    rx, ry, rw, rh = panel_rect
    nx = min(1.0, max(0.0, px / img_w))
    ny = min(1.0, max(0.0, py / img_h))
    return round(rx + nx * rw, 2), round(ry + ny * rh, 2)


def map_field_to_panel(
    fx: float,
    fy: float,
    length_m: float,
    width_m: float,
    panel_rect: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Maps a metric FRC field coordinate (meters) onto an SVG panel rectangle."""
    safe_len = max(0.1, length_m)
    safe_wid = max(0.1, width_m)
    rx, ry, rw, rh = panel_rect
    nx = min(1.0, max(0.0, fx / safe_len))
    ny = min(1.0, max(0.0, fy / safe_wid))
    return round(rx + nx * rw, 2), round(ry + ny * rh, 2)


def render_calibration_preview_svg(
    calibration: HomographyCalibrationConfig,
    preview: CalibrationPreviewResponse,
    *,
    sliced_detections: Optional[Sequence[Mapping[str, object]]] = None,
    width: int = 960,
    height: int = 380,
    title: Optional[str] = None,
) -> str:
    """Renders a standalone SVG calibration & frame-slice diagnostic dashboard."""
    header_h = 60
    footer_h = 30
    gap = 28
    pad_x = 24
    panel_w = (width - pad_x * 2 - gap) / 2.0
    panel_h = height - header_h - footer_h - 12

    left_rect = (float(pad_x), float(header_h), panel_w, panel_h)
    right_rect = (float(pad_x + panel_w + gap), float(header_h), panel_w, panel_h)

    heading = title or f"Homography Calibration & Frame Inspector — {calibration.camera_id}"
    status_label = "ACCEPTED" if preview.accepted else "RECALIBRATE"
    status_color = "#10b981" if preview.accepted else "#f59e0b"
    q = preview.quality
    det_list = list(sliced_detections or [])

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(heading)}">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0b1120" />',
        f'  <text x="{pad_x}" y="26" fill="#f8fafc" font-family="monospace" font-size="14" '
        f'font-weight="bold">{escape(heading)}</text>',
        f'  <text x="{pad_x}" y="45" fill="#94a3b8" font-family="monospace" font-size="11">'
        f'Session {escape(preview.session_id)} · cond={q.condition_number:.1f} · '
        f'mean_err={q.mean_reprojection_error_px:.2f}px · max_err={q.max_reprojection_error_px:.2f}px'
        f"</text>",
        f'  <rect x="{width - pad_x - 108}" y="14" width="108" height="24" rx="6" '
        f'fill="{status_color}" fill-opacity="0.18" stroke="{status_color}" stroke-width="1.2" />',
        f'  <text x="{width - pad_x - 54}" y="30" text-anchor="middle" fill="{status_color}" '
        f'font-family="monospace" font-size="11" font-weight="bold">{status_label}</text>',
    ]

    # Left panel: Camera image viewport
    lx, ly, lw, lh = left_rect
    lines.extend(
        [
            f'  <rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{lh:.1f}" '
            f'rx="8" fill="#0f172a" stroke="#334155" stroke-width="1.2" />',
            f'  <text x="{lx + 10:.1f}" y="{ly + 18:.1f}" fill="#38bdf8" font-family="monospace" '
            f'font-size="11">Camera Plane ({calibration.image_resolution[0]}x'
            f"{calibration.image_resolution[1]}px)</text>",
        ]
    )

    cam_poly_pts: List[str] = []
    for idx, pair in enumerate(calibration.point_pairs):
        cx, cy = map_pixel_to_panel(
            pair.image_pt.x, pair.image_pt.y, calibration.image_resolution, left_rect
        )
        cam_poly_pts.append(f"{cx},{cy}")
        label = pair.landmark_name or f"P{idx + 1}"
        lines.append(
            f'  <circle cx="{cx}" cy="{cy}" r="4.5" fill="#22d3ee" stroke="#0f172a" stroke-width="1.2" />'
        )
        lines.append(
            f'  <text x="{cx + 6:.1f}" y="{cy - 6:.1f}" fill="#cbd5e1" font-family="monospace" '
            f'font-size="9.5">{escape(label)}</text>'
        )

    if len(cam_poly_pts) == 4:
        lines.append(
            f'  <polygon points="{" ".join(cam_poly_pts)}" fill="#22d3ee" fill-opacity="0.10" '
            f'stroke="#22d3ee" stroke-width="1.5" stroke-dasharray="5 3" />'
        )

    # Render sliced frame detections (bboxes) on the camera plane
    for det in det_list:
        bbox = det.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        bx1, by1, bx2, by2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        sx1, sy1 = map_pixel_to_panel(bx1, by1, calibration.image_resolution, left_rect)
        sx2, sy2 = map_pixel_to_panel(bx2, by2, calibration.image_resolution, left_rect)
        rw = max(4.0, sx2 - sx1)
        rh = max(4.0, sy2 - sy1)
        alliance = str(det.get("alliance", "unknown")).lower()
        stroke = _ALLIANCE_STROKE.get(alliance, _ALLIANCE_STROKE["unknown"])
        resolved = det.get("resolved_team")
        track_id = det.get("track_id")
        badge = f"T{track_id} #{resolved}" if resolved is not None else f"T{track_id} (?)"
        lines.append(
            f'  <rect x="{sx1:.1f}" y="{sy1:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
            f'rx="3" fill="{stroke}" fill-opacity="0.18" stroke="{stroke}" stroke-width="1.6" />'
        )
        lines.append(
            f'  <text x="{sx1 + 3:.1f}" y="{max(ly + 30, sy1 - 4):.1f}" fill="{stroke}" '
            f'font-family="monospace" font-size="9.5">{escape(badge)}</text>'
        )

    # Right panel: Metric FRC field plane
    rx, ry, rw, rh = right_rect
    field_len = calibration.geometry.length_meters
    field_wid = calibration.geometry.width_meters
    lines.extend(
        [
            f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
            f'rx="8" fill="#0f172a" stroke="#334155" stroke-width="1.2" />',
            f'  <line x1="{rx + rw / 2.0:.1f}" y1="{ry:.1f}" x2="{rx + rw / 2.0:.1f}" '
            f'y2="{ry + rh:.1f}" stroke="#1e293b" stroke-width="1.5" stroke-dasharray="4 4" />',
            f'  <text x="{rx + 10:.1f}" y="{ry + 18:.1f}" fill="#34d399" font-family="monospace" '
            f'font-size="11">Field Plane ({field_len:.2f}m x {field_wid:.2f}m)</text>',
        ]
    )

    field_poly_pts: List[str] = []
    for idx, pair in enumerate(calibration.point_pairs):
        fx, fy = map_field_to_panel(
            pair.field_pt.x, pair.field_pt.y, field_len, field_wid, right_rect
        )
        field_poly_pts.append(f"{fx},{fy}")
        lines.append(
            f'  <circle cx="{fx}" cy="{fy}" r="4.5" fill="#34d399" stroke="#0f172a" stroke-width="1.2" />'
        )
        lines.append(
            f'  <text x="{fx + 6:.1f}" y="{fy - 6:.1f}" fill="#cbd5e1" font-family="monospace" '
            f'font-size="9.5">({pair.field_pt.x:.1f}m, {pair.field_pt.y:.1f}m)</text>'
        )

    if len(field_poly_pts) == 4:
        lines.append(
            f'  <polygon points="{" ".join(field_poly_pts)}" fill="#34d399" fill-opacity="0.10" '
            f'stroke="#34d399" stroke-width="1.5" />'
        )

    lines.append(
        f'  <text x="{pad_x}" y="{height - 10}" fill="#94a3b8" font-family="monospace" '
        f'font-size="10.5">{len(det_list)} sliced detection(s) · {escape(q.recommendation)}</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)
