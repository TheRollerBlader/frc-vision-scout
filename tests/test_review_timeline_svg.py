"""Unit tests for the FRC tracklet reconciliation timeline SVG visualizer."""

from review_reconciler import ReconciliationReport, TrackResolutionSummary, TrackletMergeCandidate
from review_session_schema import AllianceColor
from review_timeline_svg import frame_to_timeline_x, render_reconciliation_timeline_svg


class TestReviewTimelineSvg:
    def test_frame_to_timeline_x_clamps_bounds(self):
        x_start = frame_to_timeline_x(0, 100, 500, left_margin=100, right_margin=20, width=920)
        x_end = frame_to_timeline_x(999, 100, 500, left_margin=100, right_margin=20, width=920)
        x_mid = frame_to_timeline_x(300, 100, 500, left_margin=100, right_margin=20, width=920)

        assert x_start == 100.0
        assert x_end == 900.0
        assert x_mid == 500.0

    def test_renders_tracklets_override_badges_and_stitch_connectors(self):
        report = ReconciliationReport(
            match_key="2026txda_qm14",
            tracks=(
                TrackResolutionSummary(
                    track_id=1,
                    start_frame=10,
                    end_frame=120,
                    total_detections=50,
                    overridden_detections=5,
                    resolved_team=254,
                    resolved_alliance=AllianceColor.BLUE,
                    confidence_score=0.95,
                    consistency_ratio=0.92,
                ),
                TrackResolutionSummary(
                    track_id=2,
                    start_frame=140,
                    end_frame=260,
                    total_detections=40,
                    overridden_detections=0,
                    resolved_team=254,
                    resolved_alliance=AllianceColor.RED,
                    confidence_score=0.88,
                    consistency_ratio=0.85,
                ),
            ),
            merge_candidates=(
                TrackletMergeCandidate(
                    earlier_track_id=1,
                    later_track_id=2,
                    team_number=254,
                    frame_gap=20,
                ),
            ),
            override_coverage_ratio=0.0556,
            resolved_track_count=2,
        )

        svg = render_reconciliation_timeline_svg(report)

        assert svg.startswith("<svg ")
        assert svg.endswith("</svg>")
        assert "2026txda_qm14" in svg
        assert 'data-track-id="1"' in svg
        assert 'data-track-id="2"' in svg
        assert "OV:5" in svg
        assert 'data-stitch="1-2"' in svg
        assert "+20f" in svg

    def test_handles_empty_reconciliation_report(self):
        empty_report = ReconciliationReport(
            match_key="2026txda_qm99",
            tracks=(),
            merge_candidates=(),
            override_coverage_ratio=0.0,
            resolved_track_count=0,
        )

        svg = render_reconciliation_timeline_svg(empty_report)

        assert "<svg " in svg
        assert "No tracklet detections recorded" in svg
        assert svg.endswith("</svg>")
