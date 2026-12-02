"""Tracklet Reconciliation & Stitch Timeline SVG Visualizer.

Renders ReconciliationReport tracklet spans, resolved alliance colors,
human mentor override badges, and tracklet stitch connectors as a standalone
SVG timeline for FRC video review dashboards.
"""

from __future__ import annotations

from html import escape
from typing import Dict, List, Optional

from review_reconciler import ReconciliationReport
from review_session_schema import AllianceColor

_ALLIANCE_FILL: Dict[AllianceColor, str] = {
    AllianceColor.RED: "#ef4444",
    AllianceColor.BLUE: "#38bdf8",
    AllianceColor.UNKNOWN: "#94a3b8",
}


def frame_to_timeline_x(
    frame_idx: int,
    min_frame: int,
    max_frame: int,
    *,
    left_margin: int = 136,
    right_margin: int = 28,
    width: int = 920,
) -> float:
    """Maps a frame index onto the horizontal SVG timeline coordinate."""
    inner_w = max(1, width - left_margin - right_margin)
    span = max(1, max_frame - min_frame)
    clamped = min(max_frame, max(min_frame, frame_idx))
    return round(left_margin + ((clamped - min_frame) / span) * inner_w, 2)


def render_reconciliation_timeline_svg(
    report: ReconciliationReport,
    *,
    width: int = 920,
    row_height: int = 34,
    title: Optional[str] = None,
) -> str:
    """Generates a standalone SVG timeline of tracklet identities and stitch candidates."""
    header_h = 54
    footer_h = 26
    left_margin = 136
    right_margin = 28
    track_count = len(report.tracks)
    body_h = max(64, track_count * row_height + 16)
    height = header_h + body_h + footer_h

    resolved_total = f"{report.resolved_track_count}/{track_count} resolved"
    override_pct = f"{report.override_coverage_ratio * 100:.1f}% overridden"
    heading = title or f"Tracklet Reconciliation Timeline — {report.match_key}"

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(heading)}">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a" />',
        f'  <text x="20" y="24" fill="#f8fafc" font-family="monospace" font-size="13" '
        f'font-weight="bold">{escape(heading)}</text>',
        f'  <text x="20" y="42" fill="#94a3b8" font-family="monospace" font-size="11">'
        f'{escape(resolved_total)} · {escape(override_pct)} · '
        f'{len(report.merge_candidates)} stitch candidate(s)</text>',
        f'  <line x1="{left_margin}" y1="{header_h}" x2="{width - right_margin}" '
        f'y2="{header_h}" stroke="#334155" stroke-width="1" />',
    ]

    if track_count == 0:
        lines.append(
            f'  <text x="{width / 2:.1f}" y="{header_h + 36}" text-anchor="middle" '
            f'fill="#64748b" font-family="monospace" font-size="12">'
            f"No tracklet detections recorded for this match session.</text>"
        )
        lines.append("</svg>")
        return "\n".join(lines)

    min_frame = min(t.start_frame for t in report.tracks)
    max_frame = max(t.end_frame for t in report.tracks)
    if max_frame == min_frame:
        max_frame = min_frame + 1

    row_centers: Dict[int, tuple[float, float, float]] = {}

    for idx, track in enumerate(report.tracks):
        row_y = header_h + 10 + idx * row_height
        cy = row_y + row_height / 2.0 - 3
        x1 = frame_to_timeline_x(
            track.start_frame,
            min_frame,
            max_frame,
            left_margin=left_margin,
            right_margin=right_margin,
            width=width,
        )
        x2 = frame_to_timeline_x(
            track.end_frame,
            min_frame,
            max_frame,
            left_margin=left_margin,
            right_margin=right_margin,
            width=width,
        )
        bar_w = max(10.0, round(x2 - x1, 2))
        row_centers[track.track_id] = (x1, x1 + bar_w, cy)

        fill = _ALLIANCE_FILL.get(track.resolved_alliance, "#94a3b8")
        team_label = f"#{track.resolved_team}" if track.resolved_team is not None else "UNRESOLVED"

        lines.append(
            f'  <text x="20" y="{cy + 4:.1f}" fill="#cbd5e1" font-family="monospace" '
            f'font-size="11">T{track.track_id} ({escape(team_label)})</text>'
        )
        lines.append(
            f'  <rect data-track-id="{track.track_id}" x="{x1}" y="{row_y + 4}" '
            f'width="{bar_w}" height="{max(14, row_height - 14)}" rx="4" '
            f'fill="{fill}" fill-opacity="0.82" />'
        )
        badge_text = f"{track.confidence_score * 100:.0f}%"
        if track.overridden_detections > 0:
            badge_text = f"{badge_text} · OV:{track.overridden_detections}"
        lines.append(
            f'  <text x="{x1 + 6:.1f}" y="{cy + 3:.1f}" fill="#0f172a" '
            f'font-family="monospace" font-size="9" font-weight="bold">{escape(badge_text)}</text>'
        )

    for candidate in report.merge_candidates:
        earlier_pos = row_centers.get(candidate.earlier_track_id)
        later_pos = row_centers.get(candidate.later_track_id)
        if not earlier_pos or not later_pos:
            continue
        sx, sy = earlier_pos[1], earlier_pos[2]
        ex, ey = later_pos[0], later_pos[2]
        mid_x = (sx + ex) / 2.0
        mid_y = (sy + ey) / 2.0
        lines.append(
            f'  <g data-stitch="{candidate.earlier_track_id}-{candidate.later_track_id}">'
            f'<path d="M {sx:.1f} {sy:.1f} C {mid_x:.1f} {sy:.1f}, {mid_x:.1f} {ey:.1f}, '
            f'{ex:.1f} {ey:.1f}" fill="none" stroke="#f59e0b" stroke-width="2" '
            f'stroke-dasharray="4 3" />'
            f'<text x="{mid_x:.1f}" y="{mid_y - 5:.1f}" text-anchor="middle" '
            f'fill="#fbbf24" font-family="monospace" font-size="9">+{candidate.frame_gap}f</text>'
            f"</g>"
        )

    axis_y = header_h + body_h
    lines.append(
        f'  <text x="{left_margin}" y="{axis_y + 14}" fill="#64748b" '
        f'font-family="monospace" font-size="10">Frame {min_frame}</text>'
    )
    lines.append(
        f'  <text x="{width - right_margin}" y="{axis_y + 14}" text-anchor="end" '
        f'fill="#64748b" font-family="monospace" font-size="10">Frame {max_frame}</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)
