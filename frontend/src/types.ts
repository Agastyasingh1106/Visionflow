export type VideoStatus = 'uploaded' | 'processing' | 'completed' | 'failed';

export type ZoneType = 'shelf' | 'restricted' | 'checkout' | 'entrance' | 'exit';

export type InteractionType =
  | 'zone_entry'
  | 'zone_exit'
  | 'hand_near_shelf'
  | 'hand_near_torso_concealment_candidate';

export type EventType =
  | 'restricted_zone_entry'
  | 'shelf_interaction_sequence'
  | 'potential_concealment_sequence'
  | 'vlm_concealment_candidate'
  | 'general_activity_sequence';

export type ReviewStatus =
  | 'unreviewed'
  | 'confirmed_observation'
  | 'false_positive'
  | 'insufficient_evidence';

export type GraphNodeType =
  | 'video'
  | 'person'
  | 'zone'
  | 'interaction'
  | 'event'
  | 'evidence';

export interface VideoItem {
  id: string;
  filename: string;
  file_path: string;
  thumbnail_path: string | null;
  duration_sec: number | null;
  fps: number | null;
  width: number | null;
  height: number | null;
  sample_fps: number;
  status: VideoStatus;
  error_message: string | null;
  total_detections: number;
  uploaded_at: string;
}

export interface DetectionItem {
  id: number;
  video_id: string;
  track_id: string | null;
  frame_index: number;
  timestamp_ms: number;
  object_class: string;
  confidence: number;
  bbox_x1: number;
  bbox_y1: number;
  bbox_x2: number;
  bbox_y2: number;
  keypoints_json: number[][] | null;
}

export interface TrackedObjectItem {
  id: number;
  video_id: string;
  track_id: string;
  object_class: string;
  first_seen_ms: number;
  last_seen_ms: number;
  total_frames: number;
}

export interface ZoneItem {
  id: string;
  video_id: string;
  name: string;
  zone_type: ZoneType;
  polygon_json: [number, number][];
  created_at: string;
}

export interface InteractionItem {
  id: number;
  video_id: string;
  track_id: string;
  interaction_type: InteractionType;
  zone_id: string | null;
  start_ms: number;
  end_ms: number;
  confidence: number;
  description: string;
}

export interface EventStepItem {
  interaction_id: number;
  interaction_type: InteractionType;
  observation_kind: 'observed' | 'inferred_candidate';
  track_id: string;
  zone_id: string | null;
  zone_name: string | null;
  start_ms: number;
  end_ms: number;
  confidence: number;
  description: string;
}

export interface EventParticipantItem {
  id: number;
  event_id: string;
  track_id: string;
  zone_id: string | null;
  relationship_type: 'INVOLVES_PERSON' | 'OCCURRED_IN_ZONE' | 'INTERACTED_WITH_SHELF';
}

export interface EventEvidenceItem {
  id: number;
  event_id: string;
  timestamp_ms: number;
  frame_path: string;
  evidence_type: 'start_frame' | 'peak_frame' | 'end_frame';
  image_url: string;
}

export type VLMStatus =
  | 'verified'
  | 'unavailable'
  | 'disabled'
  | 'parse_error'
  | 'error';

export interface VLMVerificationItem {
  vlm_status: VLMStatus;
  model: string;
  item_placed_into_clothing_or_bag: boolean | null;
  location_on_body: string | null;
  evidence_frames: number[];
  confidence_note: string;
  grid_timestamps_ms: number[];
  verified_at: string | null;
  raw_response: string | null;
  error: string | null;
}

export interface VLMScanWindowResult {
  track_id: string | null;
  start_ms: number;
  end_ms: number;
  event_code: string | null;
  event_id: string | null;
  verification: VLMVerificationItem;
}

export interface VLMScanResponse {
  status: VLMStatus;
  windows_scanned: number;
  events_created: number;
  results: VLMScanWindowResult[];
}

export interface EventItem {
  id: string;
  video_id: string;
  event_code: string;
  event_type: EventType;
  start_ms: number;
  end_ms: number;
  title: string;
  description: string;
  review_status: ReviewStatus;
  created_at: string;
  participants: EventParticipantItem[];
  steps: EventStepItem[];
  evidence: EventEvidenceItem[];
  vlm_verification: VLMVerificationItem | null;
}

export interface GraphNodeItem {
  id: string;
  node_type: GraphNodeType;
  label: string;
  subtitle: string | null;
  timestamp_ms: number | null;
  evidence_url: string | null;
  metadata: Record<string, unknown>;
}

export interface GraphEdgeItem {
  id: string;
  source: string;
  target: string;
  relationship: string;
}

export interface GraphResponse {
  nodes: GraphNodeItem[];
  edges: GraphEdgeItem[];
}
