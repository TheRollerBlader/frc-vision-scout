from typing import List, Optional
from pydantic import BaseModel, Field


class Vector3D(BaseModel):
    x: float = Field(..., description="X coordinate in meters relative to field origin")
    y: float = Field(..., description="Y coordinate in meters relative to field origin")
    z: float = Field(..., description="Z coordinate in meters relative to field origin")


class RobotPose(BaseModel):
    timestamp: float = Field(..., description="Epoch timestamp of the observation")
    position: Vector3D
    rotation_deg: float = Field(..., description="Yaw rotation in degrees")


class ScoringEvent(BaseModel):
    match_id: str
    team_number: int
    event_type: str = Field(..., description="Type of scoring action, e.g., 'coral', 'algae' or 'goal'")
    confidence: float = Field(..., ge=0.0, le=1.0)
    scoring_pose: Optional[Vector3D] = None


class TrajectorySegment(BaseModel):
    team_number: int
    poses: List[RobotPose]
    scoring_events: List[ScoringEvent] = Field(default_factory=list)
