"""Reconciliation & tracklet-stitching engine uniting human bumper overrides
with automated TemporalBumperFilter OCR hypotheses for FRC match review.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from bumper_filter import BumperDetection, TemporalBumperFilter, TrackletHypothesis
from review_session_schema import (
    AllianceColor,
    BumperOverrideAnnotation,
    MatchReviewSession,
)


@dataclass(frozen=True)
class TrackResolutionSummary:
    """Resolved identity and span statistics for a single tracker ID."""

    track_id: int
    start_frame: int
    end_frame: int
    total_detections: int
    overridden_detections: int
    resolved_team: Optional[int]
    resolved_alliance: AllianceColor
    confidence_score: float
    consistency_ratio: float


@dataclass(frozen=True)
class TrackletMergeCandidate:
    """Pair of non-overlapping tracklets belonging to the same FRC team."""

    earlier_track_id: int
    later_track_id: int
    team_number: int
    frame_gap: int


@dataclass(frozen=True)
class ReconciliationReport:
    """Match-level summary after applying human overrides and temporal voting."""

    match_key: str
    tracks: Tuple[TrackResolutionSummary, ...]
    merge_candidates: Tuple[TrackletMergeCandidate, ...]
    override_coverage_ratio: float
    resolved_track_count: int


def _find_matching_override(
    detection: BumperDetection,
    overrides: Sequence[BumperOverrideAnnotation],
) -> Optional[BumperOverrideAnnotation]:
    for ov in overrides:
        if (
            ov.track_id == detection.track_id
            and ov.start_frame <= detection.frame_idx <= ov.end_frame
        ):
            return ov
    return None


def reconcile_track_detections(
    session: MatchReviewSession,
    detections: Sequence[BumperDetection],
    *,
    min_confidence: float = 0.50,
    majority_ratio_threshold: float = 0.60,
    max_stitch_gap_frames: int = 90,
) -> ReconciliationReport:
    """Applies human mentor overrides to raw detections, runs temporal majority
    voting per tracklet, and identifies non-overlapping tracklet stitch candidates.
    """
    if max_stitch_gap_frames < 0:
        raise ValueError("max_stitch_gap_frames must be non-negative")

    grouped: Dict[int, List[BumperDetection]] = defaultdict(list)
    for det in detections:
        grouped[det.track_id].append(det)

    bumper_filter = TemporalBumperFilter(
        window_size=max(30, len(detections) + 1),
        min_confidence=min_confidence,
        majority_ratio_threshold=majority_ratio_threshold,
    )

    summaries: List[TrackResolutionSummary] = []
    total_dets = 0
    total_overridden = 0

    for track_id in sorted(grouped.keys()):
        track_dets = sorted(grouped[track_id], key=lambda d: d.frame_idx)
        overridden_count = 0
        override_alliance: Optional[AllianceColor] = None

        for det in track_dets:
            total_dets += 1
            ov = _find_matching_override(det, session.bumper_overrides)
            if ov is not None:
                overridden_count += 1
                total_overridden += 1
                override_alliance = ov.alliance
                effective_det = BumperDetection(
                    frame_idx=det.frame_idx,
                    track_id=det.track_id,
                    team_number=ov.team_number,
                    confidence=1.0,
                    bbox=det.bbox,
                )
            else:
                effective_det = det
            bumper_filter.add_observation(effective_det)

        hypothesis: Optional[TrackletHypothesis] = bumper_filter.get_resolved_team(track_id)
        summaries.append(
            TrackResolutionSummary(
                track_id=track_id,
                start_frame=track_dets[0].frame_idx,
                end_frame=track_dets[-1].frame_idx,
                total_detections=len(track_dets),
                overridden_detections=overridden_count,
                resolved_team=hypothesis.team_number if hypothesis else None,
                resolved_alliance=override_alliance or AllianceColor.UNKNOWN,
                confidence_score=hypothesis.confidence_score if hypothesis else 0.0,
                consistency_ratio=hypothesis.consistency_ratio if hypothesis else 0.0,
            )
        )

    merge_candidates: List[TrackletMergeCandidate] = []
    by_team: Dict[int, List[TrackResolutionSummary]] = defaultdict(list)
    for s in summaries:
        if s.resolved_team is not None:
            by_team[s.resolved_team].append(s)

    for team_number, team_tracks in sorted(by_team.items()):
        ordered = sorted(team_tracks, key=lambda s: (s.start_frame, s.end_frame))
        for prev, curr in zip(ordered, ordered[1:]):
            gap = curr.start_frame - prev.end_frame
            if 0 < gap <= max_stitch_gap_frames:
                merge_candidates.append(
                    TrackletMergeCandidate(
                        earlier_track_id=prev.track_id,
                        later_track_id=curr.track_id,
                        team_number=team_number,
                        frame_gap=gap,
                    )
                )

    coverage = (total_overridden / total_dets) if total_dets > 0 else 0.0
    resolved_count = sum(1 for s in summaries if s.resolved_team is not None)

    return ReconciliationReport(
        match_key=session.video.match_key,
        tracks=tuple(summaries),
        merge_candidates=tuple(merge_candidates),
        override_coverage_ratio=round(coverage, 4),
        resolved_track_count=resolved_count,
    )
