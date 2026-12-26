import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VideoStatus = Literal["uploaded", "processing", "completed", "failed"]
ZoneType = Literal["shelf", "restricted", "checkout", "entrance", "exit"]
InteractionType = Literal[
    "zone_entry",
    "zone_exit",
    "hand_near_shelf",
    "hand_near_torso_concealment_candidate",
]
EventType = Literal[
    "restricted_zone_entry",
    "shelf_interaction_sequence",
    "potential_concealment_sequence",
    "vlm_concealment_candidate",
    "general_activity_sequence",
]
ReviewStatus = Literal[
    "unreviewed",
    "confirmed_observation",
    "false_positive",
    "insufficient_evidence",
]
AnomalyReviewStatus = Literal["unreviewed", "acknowledged", "dismissed"]
AnomalyRuleType = Literal["restricted_area_entry", "unattended_object"]
AnomalySeverity = Literal["low", "medium", "high"]
ParticipantRelationship = Literal[
    "INVOLVES_PERSON",
    "OCCURRED_IN_ZONE",
    "INTERACTED_WITH_SHELF",
]
EvidenceType = Literal["start_frame", "peak_frame", "end_frame"]


class VideoResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    file_path: str
    thumbnail_path: str | None = None
    duration_sec: float | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    sample_fps: float
    status: VideoStatus
    error_message: str | None = None
    total_detections: int
    uploaded_at: datetime


class DetectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    video_id: uuid.UUID
    track_id: str | None = None
    frame_index: int
    timestamp_ms: int
    object_class: str
    confidence: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    keypoints_json: list[list[float]] | None = None


class TrackedObjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    video_id: uuid.UUID
    track_id: str
    object_class: str
    first_seen_ms: int
    last_seen_ms: int
    total_frames: int


class ZoneCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    zone_type: ZoneType
    polygon_json: list[list[float]] = Field(..., min_length=3)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Zone name must not be blank.")
        return cleaned

    @field_validator("polygon_json")
    @classmethod
    def validate_polygon(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) < 3:
            raise ValueError("A zone polygon must have at least 3 vertices.")
        normalized: list[list[float]] = []
        for point in value:
            if len(point) != 2:
                raise ValueError("Each polygon vertex must be [x, y].")
            x, y = float(point[0]), float(point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("Polygon coordinates must be normalized between 0.0 and 1.0.")
            normalized.append([round(x, 6), round(y, 6)])
        return normalized


class ZoneResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    video_id: uuid.UUID
    name: str
    zone_type: ZoneType
    polygon_json: list[list[float]]
    created_at: datetime


class InteractionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    video_id: uuid.UUID
    track_id: str
    interaction_type: InteractionType
    zone_id: uuid.UUID | None = None
    start_ms: int
    end_ms: int
    confidence: float
    description: str


class EventStepResponse(BaseModel):
    interaction_id: int
    interaction_type: InteractionType
    observation_kind: Literal["observed", "inferred_candidate"]
    track_id: str
    zone_id: str | None = None
    zone_name: str | None = None
    start_ms: int
    end_ms: int
    confidence: float
    description: str


class EventParticipantResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event_id: uuid.UUID
    track_id: str
    zone_id: uuid.UUID | None = None
    relationship_type: ParticipantRelationship


class EventEvidenceResponse(BaseModel):
    id: int
    event_id: uuid.UUID
    timestamp_ms: int
    frame_path: str
    evidence_type: EvidenceType
    image_url: str


VLMStatus = Literal["verified", "unavailable", "disabled", "parse_error", "error"]


class VLMVerificationResponse(BaseModel):
    vlm_status: VLMStatus
    model: str
    item_placed_into_clothing_or_bag: bool | None = None
    location_on_body: str | None = None
    evidence_frames: list[int] = []
    confidence_note: str
    grid_timestamps_ms: list[int] = []
    verified_at: str | None = None
    raw_response: str | None = None
    error: str | None = None


class VLMScanWindowResult(BaseModel):
    track_id: str | None = None
    start_ms: int
    end_ms: int
    event_code: str | None = None
    event_id: uuid.UUID | None = None
    verification: VLMVerificationResponse


class VLMScanResponse(BaseModel):
    status: VLMStatus
    windows_scanned: int
    events_created: int
    results: list[VLMScanWindowResult] = []


class EventResponse(BaseModel):
    id: uuid.UUID
    video_id: uuid.UUID
    event_code: str
    event_type: EventType
    start_ms: int
    end_ms: int
    title: str
    description: str
    review_status: ReviewStatus
    created_at: datetime
    participants: list[EventParticipantResponse] = []
    steps: list[EventStepResponse] = []
    evidence: list[EventEvidenceResponse] = []
    vlm_verification: VLMVerificationResponse | None = None


class GraphNode(BaseModel):
    id: str
    node_type: Literal["video", "person", "zone", "interaction", "event", "evidence"]
    label: str
    subtitle: str | None = None
    timestamp_ms: int | None = None
    evidence_url: str | None = None
    metadata: dict[str, Any] = {}


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    relationship: Literal[
        "APPROACHED",
        "ENTERED_ZONE",
        "HAND_NEAR_SHELF",
        "CONCEALMENT_MOTION",
        "INVOLVES",
        "OCCURRED_NEAR",
        "SUPPORTED_BY",
    ]


class GraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class AnomalyRuleCreateRequest(BaseModel):
    rule_type: AnomalyRuleType
    enabled: bool = True
    config_json: dict[str, Any] | None = None


class AnomalyRuleUpdateRequest(BaseModel):
    rule_type: AnomalyRuleType | None = None
    enabled: bool | None = None
    config_json: dict[str, Any] | None = None


class AnomalyRuleResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    video_id: uuid.UUID | None
    rule_type: AnomalyRuleType
    enabled: bool
    config_json: dict[str, Any] | None = None
    created_at: datetime


class AnomalyFlagResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    video_id: uuid.UUID
    rule_id: uuid.UUID | None = None
    event_id: uuid.UUID | None = None
    track_id: str | None = None
    zone_id: uuid.UUID | None = None
    start_ms: int
    end_ms: int
    priority_score: float
    severity: AnomalySeverity
    description: str
    review_status: AnomalyReviewStatus
    created_at: datetime


class AnomalyFlagReviewUpdateRequest(BaseModel):
    review_status: AnomalyReviewStatus


class AnomalyRunResponse(BaseModel):
    flags: list[AnomalyFlagResponse]
    rule_counts: dict[str, int]
