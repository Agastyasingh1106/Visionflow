import type {
  DetectionItem,
  EventItem,
  GraphResponse,
  InteractionItem,
  TrackedObjectItem,
  VideoItem,
  VLMScanResponse,
  VLMVerificationItem,
  ZoneItem,
  ZoneType,
} from './types';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL as string | undefined
)?.replace(/\/+$/, '') || 'http://localhost:8001';

export function getVideoStreamUrl(videoId: string): string {
  return `${API_BASE_URL}/api/videos/${videoId}/stream`;
}

export function getVideoThumbnailUrl(videoId: string): string {
  return `${API_BASE_URL}/api/videos/${videoId}/thumbnail`;
}

export function resolveApiUrl(relativePath: string): string {
  if (relativePath.startsWith('http://') || relativePath.startsWith('https://')) {
    return relativePath;
  }
  return `${API_BASE_URL}${relativePath.startsWith('/') ? '' : '/'}${relativePath}`;
}

export async function fetchVideos(): Promise<VideoItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/videos`);
  if (!res.ok) {
    throw new Error(`Failed to fetch videos (${res.status})`);
  }
  return res.json();
}

export async function fetchVideo(videoId: string): Promise<VideoItem> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}`);
  if (!res.ok) {
    throw new Error(
      res.status === 404
        ? 'Video not found.'
        : `Failed to fetch video (${res.status})`
    );
  }
  return res.json();
}

export async function reprocessVideo(videoId: string): Promise<VideoItem> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/reprocess`, {
    method: 'POST',
  });
  if (!res.ok) {
    throw new Error(`Failed to start reprocessing (${res.status})`);
  }
  return res.json();
}

export async function fetchDetections(
  videoId: string,
  options?: { className?: string; trackId?: string; minConf?: number }
): Promise<DetectionItem[]> {
  const params = new URLSearchParams();
  if (options?.className && options.className !== 'all') {
    params.set('class_name', options.className);
  }
  if (options?.trackId) {
    params.set('track_id', options.trackId);
  }
  if (options?.minConf !== undefined) {
    params.set('min_conf', options.minConf.toString());
  }
  const query = params.toString();
  const url = `${API_BASE_URL}/api/videos/${videoId}/detections${query ? `?${query}` : ''}`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch detections (${res.status})`);
  }
  return res.json();
}

export async function fetchTracks(videoId: string): Promise<TrackedObjectItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/tracks`);
  if (!res.ok) {
    throw new Error(`Failed to fetch tracks (${res.status})`);
  }
  return res.json();
}

export async function fetchZones(videoId: string): Promise<ZoneItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/zones`);
  if (!res.ok) {
    throw new Error(`Failed to fetch zones (${res.status})`);
  }
  return res.json();
}

export async function createZone(
  videoId: string,
  payload: { name: string; zone_type: ZoneType; polygon_json: [number, number][] }
): Promise<ZoneItem> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/zones`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Failed to save zone (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function deleteZone(zoneId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/zones/${zoneId}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    throw new Error(`Failed to delete zone (${res.status})`);
  }
}

export async function analyzeInteractions(
  videoId: string
): Promise<InteractionItem[]> {
  const res = await fetch(
    `${API_BASE_URL}/api/videos/${videoId}/analyze-interactions`,
    { method: 'POST' }
  );
  if (!res.ok) {
    throw new Error(`Failed to analyze interactions (${res.status})`);
  }
  return res.json();
}

export async function fetchInteractions(
  videoId: string
): Promise<InteractionItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/interactions`);
  if (!res.ok) {
    throw new Error(`Failed to fetch interactions (${res.status})`);
  }
  return res.json();
}

export async function reconstructEvents(videoId: string): Promise<EventItem[]> {
  const res = await fetch(
    `${API_BASE_URL}/api/videos/${videoId}/reconstruct-events`,
    { method: 'POST' }
  );
  if (!res.ok) {
    throw new Error(`Failed to reconstruct events (${res.status})`);
  }
  return res.json();
}

export async function fetchEvents(videoId: string): Promise<EventItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/events`);
  if (!res.ok) {
    throw new Error(`Failed to fetch events (${res.status})`);
  }
  return res.json();
}

export async function verifyEventWithVLM(
  eventId: string
): Promise<VLMVerificationItem> {
  const res = await fetch(`${API_BASE_URL}/api/events/${eventId}/verify-vlm`, {
    method: 'POST',
  });
  if (!res.ok) {
    let detail = `Failed to run VLM verification (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function scanVideoWithVLM(
  videoId: string
): Promise<VLMScanResponse> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/scan-vlm`, {
    method: 'POST',
  });
  if (!res.ok) {
    let detail = `Failed to scan video with VLM (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function deleteVideo(videoId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}`, {
    method: 'DELETE',
  });
  if (!res.ok && res.status !== 204) {
    let detail = `Failed to delete video (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
}

export async function fetchEventGraph(
  videoId: string,
  options?: { eventId?: string; trackId?: string }
): Promise<GraphResponse> {
  const params = new URLSearchParams();
  if (options?.eventId) params.set('event_id', options.eventId);
  if (options?.trackId) params.set('track_id', options.trackId);
  const query = params.toString();
  const res = await fetch(
    `${API_BASE_URL}/api/videos/${videoId}/graph${query ? `?${query}` : ''}`
  );
  if (!res.ok) {
    throw new Error(`Failed to fetch event graph (${res.status})`);
  }
  return res.json();
}

export interface AnomalyFlagItem {
  id: number;
  video_id: string;
  rule_id: string | null;
  event_id: string | null;
  track_id: string | null;
  zone_id: string | null;
  start_ms: number;
  end_ms: number;
  priority_score: number;
  severity: 'low' | 'medium' | 'high';
  description: string;
  review_status: 'unreviewed' | 'acknowledged' | 'dismissed';
  created_at: string;
}

export interface AnomalyRuleItem {
  id: string;
  video_id: string | null;
  rule_type: 'restricted_area_entry' | 'unattended_object';
  enabled: boolean;
  config_json: Record<string, unknown> | null;
  created_at: string;
}

export interface AnomalyRunResponse {
  flags: AnomalyFlagItem[];
  rule_counts: Record<string, number>;
}

export async function fetchAnomalyRules(videoId: string): Promise<AnomalyRuleItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/anomaly-rules`);
  if (!res.ok) {
    throw new Error(`Failed to fetch anomaly rules (${res.status})`);
  }
  return res.json();
}

export async function createAnomalyRule(
  videoId: string,
  payload: { rule_type: 'restricted_area_entry' | 'unattended_object'; enabled?: boolean; config_json?: Record<string, unknown> }
): Promise<AnomalyRuleItem> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/anomaly-rules`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Failed to create anomaly rule (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function updateAnomalyRule(
  ruleId: string,
  payload: { rule_type?: 'restricted_area_entry' | 'unattended_object'; enabled?: boolean; config_json?: Record<string, unknown> }
): Promise<AnomalyRuleItem> {
  const res = await fetch(`${API_BASE_URL}/api/anomaly-rules/${ruleId}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Failed to update anomaly rule (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function deleteAnomalyRule(ruleId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/anomaly-rules/${ruleId}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    throw new Error(`Failed to delete anomaly rule (${res.status})`);
  }
}

export async function fetchAnomalyFlags(videoId: string): Promise<AnomalyFlagItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/anomaly-flags`);
  if (!res.ok) {
    throw new Error(`Failed to fetch anomaly flags (${res.status})`);
  }
  return res.json();
}

export async function runAnomalyDetection(videoId: string): Promise<AnomalyRunResponse> {
  const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/run-anomaly-detection`, {
    method: 'POST',
  });
  if (!res.ok) {
    throw new Error(`Failed to run anomaly detection (${res.status})`);
  }
  return res.json();
}

export async function fetchAnomalyFlag(flagId: number): Promise<AnomalyFlagItem> {
  const res = await fetch(`${API_BASE_URL}/api/anomaly-flags/${flagId}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch anomaly flag (${res.status})`);
  }
  return res.json();
}

export async function updateAnomalyFlagReview(
  flagId: number,
  status: 'unreviewed' | 'acknowledged' | 'dismissed'
): Promise<AnomalyFlagItem> {
  const res = await fetch(`${API_BASE_URL}/api/anomaly-flags/${flagId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ review_status: status }),
  });
  if (!res.ok) {
    throw new Error(`Failed to update anomaly flag review status (${res.status})`);
  }
  return res.json();
}

export function uploadVideo(
  file: File,
  onProgress?: (percent: number) => void
): Promise<VideoItem> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE_URL}/api/videos/upload`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as VideoItem);
        } catch {
          reject(new Error('Invalid JSON response from server.'));
        }
      } else {
        let message = `Upload failed (${xhr.status})`;
        try {
          const parsed = JSON.parse(xhr.responseText);
          if (parsed?.detail) message = String(parsed.detail);
        } catch {
          // keep default error message
        }
        reject(new Error(message));
      }
    };

    xhr.onerror = () => {
      reject(new Error('Network error while uploading video. Is the backend running?'));
    };

    const formData = new FormData();
    formData.append('file', file);
    xhr.send(formData);
  });
}
