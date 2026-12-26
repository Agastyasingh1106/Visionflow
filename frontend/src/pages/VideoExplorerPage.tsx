import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  CalendarClock,
  Check,
  Eye,
  EyeOff,
  GitFork,
  Loader2,
  Maximize2,
  Minimize2,
  Pentagon,
  Plus,
  RefreshCw,
  ScanSearch,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Table2,
  Trash2,
  Undo2,
  Users,
  Workflow,
  X,
} from 'lucide-react';
import {
  analyzeInteractions,
  createAnomalyRule,
  createZone,
  deleteAnomalyRule,
  deleteVideo,
  deleteZone,
  fetchAnomalyFlags,
  fetchAnomalyRules,
  fetchDetections,
  fetchEventGraph,
  fetchEvents,
  fetchInteractions,
  fetchTracks,
  fetchVideo,
  fetchZones,
  getVideoStreamUrl,
  reconstructEvents,
  reprocessVideo,
  resolveApiUrl,
  runAnomalyDetection,
  scanVideoWithVLM,
  updateAnomalyFlagReview,
  updateAnomalyRule,
  verifyEventWithVLM,
  type AnomalyFlagItem,
  type AnomalyRuleItem,
} from '../api';
import { EventGraphView } from '../components/EventGraphView';
import { StatusBadge } from '../components/StatusBadge';
import type {
  DetectionItem,
  EventItem,
  GraphResponse,
  InteractionItem,
  TrackedObjectItem,
  VideoItem,
  ZoneItem,
  ZoneType,
} from '../types';
import {
  EVENT_META,
  formatDuration,
  formatTimestampMs,
  getClassColor,
  getZoneColor,
  INTERACTION_META,
  POSE_EDGE_COLORS,
  POSE_EDGES,
  ZONE_TYPES,
} from '../utils';

type SidebarTab = 'detections' | 'tracks' | 'interactions' | 'events' | 'graph' | 'anomalies';

const SEVERITY_BADGE_CLASS: Record<'low' | 'medium' | 'high', string> = {
  low: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  medium: 'bg-amber-500/15 text-amber-300 border-amber-500/35',
  high: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
};

const FLAG_REVIEW_BADGE_CLASS: Record<'unreviewed' | 'acknowledged' | 'dismissed', string> = {
  unreviewed: 'bg-slate-800 text-slate-300 border-slate-700',
  acknowledged: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  dismissed: 'bg-slate-700/40 text-slate-400 border-slate-700',
};

interface FrameBucket {
  timestampMs: number;
  frameIndex: number;
  items: DetectionItem[];
}

const MAX_RENDERED_TABLE_ROWS = 400;
const KEYPOINT_DRAW_CONF = 0.25;

function findNearestBucket(
  buckets: FrameBucket[],
  targetMs: number,
  toleranceMs: number
): FrameBucket | null {
  if (buckets.length === 0) return null;

  let low = 0;
  let high = buckets.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (buckets[mid].timestampMs < targetMs) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }

  let best = buckets[low];
  let bestDiff = Math.abs(best.timestampMs - targetMs);

  if (low > 0) {
    const prev = buckets[low - 1];
    const prevDiff = Math.abs(prev.timestampMs - targetMs);
    if (prevDiff < bestDiff) {
      best = prev;
      bestDiff = prevDiff;
    }
  }

  return bestDiff <= toleranceMs ? best : null;
}

function getRenderedVideoRect(video: HTMLVideoElement): {
  offsetX: number;
  offsetY: number;
  width: number;
  height: number;
} {
  const containerW = video.clientWidth;
  const containerH = video.clientHeight;
  const naturalW = video.videoWidth;
  const naturalH = video.videoHeight;

  if (!containerW || !containerH || !naturalW || !naturalH) {
    return { offsetX: 0, offsetY: 0, width: containerW, height: containerH };
  }

  const containerRatio = containerW / containerH;
  const videoRatio = naturalW / naturalH;

  if (videoRatio > containerRatio) {
    const width = containerW;
    const height = containerW / videoRatio;
    return { offsetX: 0, offsetY: (containerH - height) / 2, width, height };
  }

  const height = containerH;
  const width = containerH * videoRatio;
  return { offsetX: (containerW - width) / 2, offsetY: 0, width, height };
}

export function VideoExplorerPage() {
  const { videoId } = useParams<{ videoId: string }>();

  const [video, setVideo] = useState<VideoItem | null>(null);
  const [detections, setDetections] = useState<DetectionItem[]>([]);
  const [tracks, setTracks] = useState<TrackedObjectItem[]>([]);
  const [zones, setZones] = useState<ZoneItem[]>([]);
  const [interactions, setInteractions] = useState<InteractionItem[]>([]);
  const [events, setEvents] = useState<EventItem[]>([]);
  const [graph, setGraph] = useState<GraphResponse>({ nodes: [], edges: [] });
  const [anomalyRules, setAnomalyRules] = useState<AnomalyRuleItem[]>([]);
  const [anomalyFlags, setAnomalyFlags] = useState<AnomalyFlagItem[]>([]);
  const [newRuleType, setNewRuleType] = useState<'restricted_area_entry' | 'unattended_object'>(
    'restricted_area_entry'
  );
  const [newRuleDurationSec, setNewRuleDurationSec] = useState<string>('30');
  const [runningAnomaly, setRunningAnomaly] = useState(false);
  const [savingRule, setSavingRule] = useState(false);
  const [verifyingEventId, setVerifyingEventId] = useState<string | null>(null);
  const [scanningVLM, setScanningVLM] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);

  // Overlay controls
  const [showOverlay, setShowOverlay] = useState(true);
  const [showPoseSkeleton, setShowPoseSkeleton] = useState(true);
  const [showZones, setShowZones] = useState(true);
  const [selectedClass, setSelectedClass] = useState<string>('all');
  const [selectedTrackId, setSelectedTrackId] = useState<string | null>(null);
  const [minConfidence, setMinConfidence] = useState<number>(0.35);

  // Zone drawing state
  const [isDrawingZone, setIsDrawingZone] = useState(false);
  const [draftPoints, setDraftPoints] = useState<[number, number][]>([]);
  const [zoneName, setZoneName] = useState('');
  const [zoneType, setZoneType] = useState<ZoneType>('shelf');
  const [savingZone, setSavingZone] = useState(false);

  // Action spinners
  const [analyzing, setAnalyzing] = useState(false);
  const [reconstructing, setReconstructing] = useState(false);
  const [reprocessing, setReprocessing] = useState(false);
  const [deletingVideo, setDeletingVideo] = useState(false);
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  // Graph filter & expansion
  const [graphEventFilter, setGraphEventFilter] = useState('');
  const [graphTrackFilter, setGraphTrackFilter] = useState('');
  const [graphExpanded, setGraphExpanded] = useState(false);
  const [evidencePreview, setEvidencePreview] = useState<{
    url: string;
    title: string;
  } | null>(null);

  // Sidebar state
  const [activeTab, setActiveTab] = useState<SidebarTab>('detections');
  const [currentMs, setCurrentMs] = useState<number>(0);
  const [visibleBoxCount, setVisibleBoxCount] = useState<number>(0);
  const [activeTimestampMs, setActiveTimestampMs] = useState<number | null>(null);
  const [showAllRows, setShowAllRows] = useState(false);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);

  const loadVideo = useCallback(async () => {
    if (!videoId) return;
    try {
      const data = await fetchVideo(videoId);
      setVideo(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load video.');
    } finally {
      setLoading(false);
    }
  }, [videoId]);

  const refreshGraph = useCallback(
    async (opts?: { eventId?: string; trackId?: string }) => {
      if (!videoId) return;
      try {
        const g = await fetchEventGraph(videoId, {
          eventId: opts?.eventId ?? (graphEventFilter || undefined),
          trackId: opts?.trackId ?? (graphTrackFilter || undefined),
        });
        setGraph(g);
      } catch {
        // non-blocking
      }
    },
    [videoId, graphEventFilter, graphTrackFilter]
  );

  useEffect(() => {
    setLoading(true);
    setDetections([]);
    setTracks([]);
    setZones([]);
    setInteractions([]);
    setEvents([]);
    setGraph({ nodes: [], edges: [] });
    setAnomalyRules([]);
    setAnomalyFlags([]);
    setGraphEventFilter('');
    setGraphTrackFilter('');
    setSelectedClass('all');
    setSelectedTrackId(null);
    setIsDrawingZone(false);
    setDraftPoints([]);
    setShowAllRows(false);
    setActionMessage(null);
    void loadVideo();
  }, [loadVideo]);

  useEffect(() => {
    if (!video) return;
    if (video.status !== 'uploaded' && video.status !== 'processing') return;
    const timer = window.setInterval(() => {
      void loadVideo();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [video, loadVideo]);

  useEffect(() => {
    if (!videoId) return;
    let cancelled = false;

    fetchZones(videoId)
      .then((z) => {
        if (!cancelled) setZones(z);
      })
      .catch(() => {});

    if (video?.status !== 'completed') return;

    Promise.all([
      fetchDetections(videoId),
      fetchTracks(videoId),
      fetchInteractions(videoId),
      fetchEvents(videoId),
      fetchEventGraph(videoId),
      fetchAnomalyRules(videoId),
      fetchAnomalyFlags(videoId),
    ])
      .then(([detRows, trackRows, interactionRows, eventRows, graphData, ruleRows, flagRows]) => {
        if (cancelled) return;
        setDetections(detRows);
        setTracks(trackRows);
        setInteractions(interactionRows);
        setEvents(eventRows);
        setGraph(graphData);
        setAnomalyRules(ruleRows);
        setAnomalyFlags(flagRows);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load video analytics.');
        }
      });

    return () => {
      cancelled = true;
    };
  }, [videoId, video?.status]);

  // Refetch subgraph when graph filters change
  useEffect(() => {
    if (!videoId || video?.status !== 'completed') return;
    void refreshGraph({
      eventId: graphEventFilter || undefined,
      trackId: graphTrackFilter || undefined,
    });
  }, [videoId, video?.status, graphEventFilter, graphTrackFilter, refreshGraph]);

  const zoneById = useMemo(() => {
    const map = new Map<string, ZoneItem>();
    for (const z of zones) map.set(z.id, z);
    return map;
  }, [zones]);

  const needsPhase2Reprocess = useMemo(() => {
    if (video?.status !== 'completed' || detections.length === 0) return false;
    return tracks.length === 0 && detections.every((d) => d.track_id == null);
  }, [video?.status, detections, tracks.length]);

  const classCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const det of detections) {
      if (det.confidence < minConfidence) continue;
      if (selectedTrackId && det.track_id !== selectedTrackId) continue;
      counts.set(det.object_class, (counts.get(det.object_class) ?? 0) + 1);
    }
    return counts;
  }, [detections, minConfidence, selectedTrackId]);

  const availableClasses = useMemo(() => {
    const set = new Set<string>();
    for (const det of detections) set.add(det.object_class);
    return Array.from(set).sort();
  }, [detections]);

  const filteredTableDetections = useMemo(() => {
    return detections.filter((det) => {
      if (det.confidence < minConfidence) return false;
      if (selectedClass !== 'all' && det.object_class !== selectedClass) return false;
      if (selectedTrackId && det.track_id !== selectedTrackId) return false;
      return true;
    });
  }, [detections, minConfidence, selectedClass, selectedTrackId]);

  const canvasDetections = useMemo(() => {
    return detections.filter((det) => {
      if (det.confidence < minConfidence) return false;
      if (selectedClass !== 'all' && det.object_class !== selectedClass) return false;
      return true;
    });
  }, [detections, minConfidence, selectedClass]);

  const frameBuckets = useMemo<FrameBucket[]>(() => {
    const map = new Map<number, FrameBucket>();
    for (const det of canvasDetections) {
      let bucket = map.get(det.timestamp_ms);
      if (!bucket) {
        bucket = {
          timestampMs: det.timestamp_ms,
          frameIndex: det.frame_index,
          items: [],
        };
        map.set(det.timestamp_ms, bucket);
      }
      bucket.items.push(det);
    }
    return Array.from(map.values()).sort((a, b) => a.timestampMs - b.timestampMs);
  }, [canvasDetections]);

  const toleranceMs = useMemo(() => {
    const sampleFps = video?.sample_fps && video.sample_fps > 0 ? video.sample_fps : 10;
    return Math.max(120, (1000 / sampleFps) * 0.75);
  }, [video?.sample_fps]);

  const drawOverlay = useCallback(() => {
    const videoEl = videoRef.current;
    const canvasEl = canvasRef.current;
    if (!videoEl || !canvasEl) return;

    const cssW = videoEl.clientWidth;
    const cssH = videoEl.clientHeight;
    if (cssW === 0 || cssH === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvasEl.width !== targetW || canvasEl.height !== targetH) {
      canvasEl.width = targetW;
      canvasEl.height = targetH;
    }

    const ctx = canvasEl.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const rect = getRenderedVideoRect(videoEl);
    const ms = Math.round(videoEl.currentTime * 1000);
    setCurrentMs(ms);

    // 1) Draw saved zones
    if (showZones || isDrawingZone) {
      ctx.font = '600 11px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.textBaseline = 'middle';
      for (const zone of zones) {
        if (zone.polygon_json.length < 3) continue;
        const zColor = getZoneColor(zone.zone_type);
        ctx.save();
        ctx.beginPath();
        zone.polygon_json.forEach(([nx, ny], idx) => {
          const px = rect.offsetX + nx * rect.width;
          const py = rect.offsetY + ny * rect.height;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fillStyle = `${zColor}1E`;
        ctx.fill();
        ctx.strokeStyle = `${zColor}CC`;
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        const [lxNorm, lyNorm] = zone.polygon_json[0];
        const label = `${zone.name} (${zone.zone_type})`;
        const tw = ctx.measureText(label).width + 10;
        const lx = Math.max(
          rect.offsetX + 2,
          Math.min(rect.offsetX + lxNorm * rect.width, rect.offsetX + rect.width - tw - 2)
        );
        const ly = Math.max(rect.offsetY + 2, rect.offsetY + lyNorm * rect.height - 20);
        ctx.fillStyle = `${zColor}E6`;
        ctx.beginPath();
        ctx.roundRect(lx, ly, tw, 18, 4);
        ctx.fill();
        ctx.fillStyle = '#020617';
        ctx.fillText(label, lx + 5, ly + 9.5);
        ctx.restore();
      }
    }

    // 2) Draft polygon while drawing
    if (isDrawingZone && draftPoints.length > 0) {
      const zColor = getZoneColor(zoneType);
      ctx.save();
      ctx.beginPath();
      draftPoints.forEach(([nx, ny], idx) => {
        const px = rect.offsetX + nx * rect.width;
        const py = rect.offsetY + ny * rect.height;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      if (draftPoints.length >= 3) {
        ctx.closePath();
        ctx.fillStyle = `${zColor}2B`;
        ctx.fill();
      }
      ctx.strokeStyle = zColor;
      ctx.lineWidth = 2.5;
      ctx.stroke();

      draftPoints.forEach(([nx, ny], idx) => {
        const px = rect.offsetX + nx * rect.width;
        const py = rect.offsetY + ny * rect.height;
        ctx.fillStyle = idx === 0 ? '#ffffff' : zColor;
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#020617';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });
      ctx.restore();
    }

    // 3) Boxes + track IDs + pose skeletons
    const bucket = findNearestBucket(frameBuckets, ms, toleranceMs);
    setActiveTimestampMs(bucket ? bucket.timestampMs : null);

    if (!bucket || bucket.items.length === 0 || (!showOverlay && !showPoseSkeleton)) {
      setVisibleBoxCount(0);
      return;
    }

    setVisibleBoxCount(bucket.items.length);
    ctx.lineJoin = 'round';
    ctx.font = '600 12px Inter, ui-sans-serif, system-ui, sans-serif';
    ctx.textBaseline = 'middle';

    for (const det of bucket.items) {
      const isSelected = selectedTrackId === null || det.track_id === selectedTrackId;
      const color = getClassColor(det.object_class);

      ctx.save();
      ctx.globalAlpha = isSelected ? 1.0 : 0.22;

      if (showOverlay) {
        const x = rect.offsetX + det.bbox_x1 * rect.width;
        const y = rect.offsetY + det.bbox_y1 * rect.height;
        const w = Math.max(0, (det.bbox_x2 - det.bbox_x1) * rect.width);
        const h = Math.max(0, (det.bbox_y2 - det.bbox_y1) * rect.height);

        ctx.fillStyle = `${color}18`;
        ctx.fillRect(x, y, w, h);

        ctx.strokeStyle = color;
        ctx.lineWidth = selectedTrackId && det.track_id === selectedTrackId ? 3 : 2;
        ctx.strokeRect(x, y, w, h);

        const labelParts: string[] = [];
        if (det.track_id) labelParts.push(det.track_id);
        labelParts.push(det.object_class);
        labelParts.push(`${(det.confidence * 100).toFixed(0)}%`);
        const label = labelParts.join(' ');

        const metrics = ctx.measureText(label);
        const padX = 6;
        const pillW = metrics.width + padX * 2;
        const pillH = 20;
        const pillX = Math.max(rect.offsetX, Math.min(x, rect.offsetX + rect.width - pillW));
        const pillY = y >= rect.offsetY + pillH + 2 ? y - pillH - 2 : y + 2;

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 4);
        ctx.fill();

        ctx.fillStyle = '#020617';
        ctx.fillText(label, pillX + padX, pillY + pillH / 2 + 0.5);
      }

      if (showPoseSkeleton && det.keypoints_json && det.keypoints_json.length >= 17) {
        const kpts = det.keypoints_json;
        for (const [i, j, group] of POSE_EDGES) {
          const a = kpts[i];
          const b = kpts[j];
          if (!a || !b || a[2] < KEYPOINT_DRAW_CONF || b[2] < KEYPOINT_DRAW_CONF) {
            continue;
          }
          ctx.beginPath();
          ctx.moveTo(rect.offsetX + a[0] * rect.width, rect.offsetY + a[1] * rect.height);
          ctx.lineTo(rect.offsetX + b[0] * rect.width, rect.offsetY + b[1] * rect.height);
          ctx.strokeStyle = POSE_EDGE_COLORS[group];
          ctx.lineWidth = group === 'torso' || group === 'arm' ? 2.5 : 1.75;
          ctx.stroke();
        }

        for (let idx = 0; idx < kpts.length; idx++) {
          const kp = kpts[idx];
          if (!kp || kp[2] < KEYPOINT_DRAW_CONF) continue;
          const kx = rect.offsetX + kp[0] * rect.width;
          const ky = rect.offsetY + kp[1] * rect.height;
          const isWrist = idx === 9 || idx === 10;
          const isTorsoCorner = idx === 5 || idx === 6 || idx === 11 || idx === 12;

          ctx.beginPath();
          ctx.arc(kx, ky, isWrist ? 5 : isTorsoCorner ? 3.5 : 2.5, 0, Math.PI * 2);
          ctx.fillStyle = isWrist ? '#fb7185' : isTorsoCorner ? '#facc15' : '#ffffff';
          ctx.fill();
          ctx.strokeStyle = '#020617';
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }

      ctx.restore();
    }
  }, [
    draftPoints,
    frameBuckets,
    isDrawingZone,
    selectedTrackId,
    showOverlay,
    showPoseSkeleton,
    showZones,
    toleranceMs,
    zoneType,
    zones,
  ]);

  useEffect(() => {
    drawOverlay();
  }, [drawOverlay]);

  useEffect(() => {
    const videoEl = videoRef.current;
    if (!videoEl) return;
    const observer = new ResizeObserver(() => drawOverlay());
    observer.observe(videoEl);
    return () => observer.disconnect();
  }, [drawOverlay]);

  const stopLoop = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const startLoop = useCallback(() => {
    stopLoop();
    const tick = () => {
      drawOverlay();
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [drawOverlay, stopLoop]);

  useEffect(() => stopLoop, [stopLoop]);

  const handleSeekTo = useCallback(
    (timestampMs: number) => {
      const videoEl = videoRef.current;
      if (!videoEl) return;
      videoEl.currentTime = timestampMs / 1000;
      drawOverlay();
    },
    [drawOverlay]
  );

  const handleDeleteVideo = useCallback(async () => {
    if (!videoId) return;
    setDeletingVideo(true);
    setDeleteError(null);
    try {
      await deleteVideo(videoId);
      window.location.href = '/';
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : 'Failed to delete video.');
      setDeletingVideo(false);
    }
  }, [videoId]);

  const handleCanvasClick = useCallback(
    (event: React.MouseEvent<HTMLCanvasElement>) => {
      if (!isDrawingZone) return;
      const videoEl = videoRef.current;
      const canvasEl = canvasRef.current;
      if (!videoEl || !canvasEl) return;

      const bounds = canvasEl.getBoundingClientRect();
      const clickX = event.clientX - bounds.left;
      const clickY = event.clientY - bounds.top;
      const rect = getRenderedVideoRect(videoEl);
      if (rect.width <= 0 || rect.height <= 0) return;

      const normX = Math.max(0, Math.min(1, (clickX - rect.offsetX) / rect.width));
      const normY = Math.max(0, Math.min(1, (clickY - rect.offsetY) / rect.height));
      setDraftPoints((prev) => [...prev, [Number(normX.toFixed(5)), Number(normY.toFixed(5))]]);
    },
    [isDrawingZone]
  );

  const handleSaveZone = async () => {
    if (!videoId || draftPoints.length < 3) return;
    const trimmed = zoneName.trim() || `Zone ${zones.length + 1}`;
    setSavingZone(true);
    setActionMessage(null);
    try {
      const saved = await createZone(videoId, {
        name: trimmed,
        zone_type: zoneType,
        polygon_json: draftPoints,
      });
      setZones((prev) => [...prev, saved]);
      setDraftPoints([]);
      setZoneName('');
      setIsDrawingZone(false);
      setActionMessage(`Saved zone "${saved.name}". Click "Analyze Interactions" to evaluate signals.`);
      void refreshGraph();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save zone.');
    } finally {
      setSavingZone(false);
    }
  };

  const handleDeleteZone = async (zone: ZoneItem) => {
    try {
      await deleteZone(zone.id);
      setZones((prev) => prev.filter((z) => z.id !== zone.id));
      setActionMessage(`Deleted zone "${zone.name}".`);
      void refreshGraph();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete zone.');
    }
  };

  const handleAnalyzeInteractions = async () => {
    if (!videoId) return;
    setAnalyzing(true);
    setActionMessage(null);
    try {
      const results = await analyzeInteractions(videoId);
      setInteractions(results);
      setActiveTab('interactions');
      setActionMessage(
        results.length === 0
          ? zones.length === 0
            ? 'Draw at least one shelf/zone polygon first to analyze interactions.'
            : 'Analysis complete: 0 interaction signals found with current zones.'
          : `Analysis complete: ${results.length} interaction signal${results.length === 1 ? '' : 's'} detected. Click "Reconstruct Events" next.`
      );
      void refreshGraph();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to analyze interactions.');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleReconstructEvents = async () => {
    if (!videoId) return;
    setReconstructing(true);
    setActionMessage(null);
    try {
      const rebuilt = await reconstructEvents(videoId);
      setEvents(rebuilt);
      setGraphEventFilter('');
      setGraphTrackFilter('');
      const updatedGraph = await fetchEventGraph(videoId);
      setGraph(updatedGraph);
      setActiveTab('events');
      setActionMessage(
        rebuilt.length === 0
          ? 'No events reconstructed yet. Run "Analyze Interactions" with shelf/zone polygons first.'
          : `Reconstructed ${rebuilt.length} event${rebuilt.length === 1 ? '' : 's'} with evidence snapshots and refreshed Event Relationship Graph.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to reconstruct events.');
    } finally {
      setReconstructing(false);
    }
  };

  const handleAddAnomalyRule = async () => {
    if (!videoId) return;
    setSavingRule(true);
    setActionMessage(null);
    try {
      const configJson: Record<string, unknown> =
        newRuleType === 'unattended_object'
          ? { unattended_duration_ms: Math.max(1000, Math.round((Number(newRuleDurationSec) || 30) * 1000)) }
          : {};
      const created = await createAnomalyRule(videoId, {
        rule_type: newRuleType,
        enabled: true,
        config_json: configJson,
      });
      setAnomalyRules((prev) => [...prev, created]);
      setActionMessage(`Added anomaly rule "${created.rule_type.replace(/_/g, ' ')}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create anomaly rule.');
    } finally {
      setSavingRule(false);
    }
  };

  const handleToggleAnomalyRule = async (rule: AnomalyRuleItem) => {
    try {
      const updated = await updateAnomalyRule(rule.id, { enabled: !rule.enabled });
      setAnomalyRules((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update anomaly rule.');
    }
  };

  const handleDeleteAnomalyRule = async (ruleId: string) => {
    try {
      await deleteAnomalyRule(ruleId);
      setAnomalyRules((prev) => prev.filter((r) => r.id !== ruleId));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete anomaly rule.');
    }
  };

  const handleRunAnomalyDetection = async () => {
    if (!videoId) return;
    setRunningAnomaly(true);
    setActionMessage(null);
    try {
      const res = await runAnomalyDetection(videoId);
      setAnomalyFlags(res.flags);
      setActiveTab('anomalies');
      setActionMessage(
        res.flags.length === 0
          ? anomalyRules.some((r) => r.enabled)
            ? 'Anomaly check complete: 0 flags triggered by current enabled rules.'
            : 'No enabled anomaly rules configured. Add a rule in the Anomalies tab first.'
          : `Anomaly check complete: ${res.flags.length} review-priority flag${res.flags.length === 1 ? '' : 's'} generated.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to run anomaly detection.');
    } finally {
      setRunningAnomaly(false);
    }
  };

  const handleUpdateFlagReview = async (
    flagId: number,
    status: 'unreviewed' | 'acknowledged' | 'dismissed'
  ) => {
    try {
      const updated = await updateAnomalyFlagReview(flagId, status);
      setAnomalyFlags((prev) => prev.map((f) => (f.id === updated.id ? updated : f)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update flag review status.');
    }
  };

  const handleVerifyEventWithVLM = async (eventId: string, eventCode: string) => {
    setVerifyingEventId(eventId);
    setActionMessage(null);
    setError(null);
    try {
      const result = await verifyEventWithVLM(eventId);
      setEvents((prev) =>
        prev.map((ev) => (ev.id === eventId ? { ...ev, vlm_verification: result } : ev))
      );
      if (result.vlm_status === 'verified') {
        const verdict =
          result.item_placed_into_clothing_or_bag === true
            ? `placed into ${result.location_on_body ?? 'clothing/bag'}`
            : result.item_placed_into_clothing_or_bag === false
              ? 'no clothing/bag placement observed'
              : 'inconclusive';
        setActionMessage(`VLM verification complete for ${eventCode}: ${verdict}.`);
      } else if (result.vlm_status === 'unavailable') {
        setActionMessage(`VLM unavailable for ${eventCode}: ${result.confidence_note}`);
      } else {
        setActionMessage(`VLM check (${result.vlm_status}) for ${eventCode}: ${result.confidence_note}`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to verify event with VLM.');
    } finally {
      setVerifyingEventId(null);
    }
  };

  const handleScanVideoWithVLM = async () => {
    if (!videoId) return;
    setScanningVLM(true);
    setActionMessage(null);
    setError(null);
    try {
      const scanRes = await scanVideoWithVLM(videoId);
      const [refreshedEvents, refreshedGraph] = await Promise.all([
        fetchEvents(videoId),
        fetchEventGraph(videoId),
      ]);
      setEvents(refreshedEvents);
      setGraph(refreshedGraph);
      setActiveTab('events');

      if (scanRes.status === 'unavailable' || scanRes.status === 'disabled') {
        const firstNote = scanRes.results[0]?.verification?.confidence_note;
        setActionMessage(
          firstNote ?? `VLM scan ${scanRes.status}. Check that LM Studio is running.`
        );
      } else if (scanRes.events_created > 0) {
        setActionMessage(
          `VLM scan complete (${scanRes.windows_scanned} window${scanRes.windows_scanned === 1 ? '' : 's'}): created ${scanRes.events_created} concealment candidate event${scanRes.events_created === 1 ? '' : 's'}.`
        );
      } else {
        setActionMessage(
          `VLM scan complete (${scanRes.windows_scanned} window${scanRes.windows_scanned === 1 ? '' : 's'}): no clothing/bag placement observed.`
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to scan video with VLM.');
    } finally {
      setScanningVLM(false);
    }
  };

  const handleReprocess = async () => {
    if (!videoId) return;
    setReprocessing(true);
    setActionMessage(null);
    try {
      const updated = await reprocessVideo(videoId);
      setVideo(updated);
      setDetections([]);
      setTracks([]);
      setInteractions([]);
      setEvents([]);
      setGraph({ nodes: [], edges: [] });
      setAnomalyFlags([]);
      setActionMessage('Queued tracking & pose reprocessing…');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to reprocess video.');
    } finally {
      setReprocessing(false);
    }
  };

  const displayedRows = showAllRows
    ? filteredTableDetections
    : filteredTableDetections.slice(0, MAX_RENDERED_TABLE_ROWS);

  if (loading) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-cyan-400" />
        Loading video explorer…
      </div>
    );
  }

  if (!video) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-12">
        <Link
          to="/"
          className="inline-flex items-center gap-1.5 text-sm text-cyan-400 hover:text-cyan-300"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Dashboard
        </Link>
        <div className="mt-4 rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-rose-300">
          {error ?? 'Video not found.'}
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1680px] space-y-4 px-4 py-5 sm:px-6 lg:px-8">
      {/* Header & Metadata */}
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div className="min-w-0">
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 transition hover:text-cyan-300"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Dashboard
          </Link>
          <div className="mt-1 flex flex-wrap items-center gap-3">
            <h1 className="truncate text-xl font-semibold tracking-tight text-white sm:text-2xl">
              {video.filename}
            </h1>
            <StatusBadge status={video.status} />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap gap-2 text-xs text-slate-300">
            <MetaPill label="Duration" value={formatDuration(video.duration_sec)} />
            <MetaPill
              label="Resolution"
              value={video.width && video.height ? `${video.width}×${video.height}` : '—'}
            />
            <MetaPill
              label="FPS"
              value={
                video.fps
                  ? `${video.fps.toFixed(1)} → ${video.sample_fps} sampled`
                  : `${video.sample_fps} sampled`
              }
            />
            <MetaPill label="Tracks" value={`${tracks.length}`} />
            <MetaPill label="Events" value={`${events.length}`} />
          </div>
          <button
            type="button"
            disabled={scanningVLM || video.status !== 'completed'}
            onClick={() => void handleScanVideoWithVLM()}
            title="Scan video directly with Qwen2.5-VL (works even when Signals and Events are 0)"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-violet-500/50 bg-violet-500/15 px-3 py-1.5 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {scanningVLM ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Scanning VLM…
              </>
            ) : (
              <>
                <ScanSearch className="h-3.5 w-3.5" />
                Scan with VLM
              </>
            )}
          </button>
          <button
            type="button"
            onClick={() => {
              setDeleteError(null);
              setDeleteConfirmOpen(true);
            }}
            title="Delete video"
            aria-label="Delete video"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm font-medium text-slate-300 transition hover:border-rose-500/50 hover:bg-rose-500/20 hover:text-white"
          >
            <Trash2 className="h-4 w-4" />
            Delete
          </button>
        </div>
      </div>

      {/* Banners */}
      {error && (
        <div className="flex items-center justify-between rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            className="cursor-pointer text-rose-300 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {actionMessage && (
        <div className="flex items-center justify-between rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-4 py-2.5 text-xs text-cyan-200">
          <span>{actionMessage}</span>
          <button
            type="button"
            onClick={() => setActionMessage(null)}
            className="cursor-pointer text-cyan-300 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {needsPhase2Reprocess && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <span>
            This video was processed in Phase 1 (without tracking IDs or pose keypoints). Reprocess it to unlock tracking, skeletons, interactions, events, and the graph.
          </span>
          <button
            type="button"
            disabled={reprocessing}
            onClick={() => void handleReprocess()}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-amber-400/50 bg-amber-500/20 px-3 py-1.5 font-medium text-amber-100 transition hover:bg-amber-500/30 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${reprocessing ? 'animate-spin' : ''}`} />
            Run Tracking &amp; Pose
          </button>
        </div>
      )}

      {(video.status === 'uploaded' || video.status === 'processing') && (
        <div className="flex items-center gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
          <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-400" />
          <span>
            {video.status === 'uploaded'
              ? 'Queued for tracking & YOLO11-Pose processing…'
              : 'Running tracking and YOLO11-Pose (FP16 CUDA) on video…'}
          </span>
        </div>
      )}

      {video.status === 'failed' && (
        <div className="flex items-start gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div>
            <p className="font-medium">Processing failed</p>
            {video.error_message && (
              <p className="mt-0.5 text-xs text-rose-300/90">{video.error_message}</p>
            )}
          </div>
        </div>
      )}

      {/* Main Split Workspace */}
      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_470px]">
        {/* Left: Player + Canvas + Controls */}
        <div className="space-y-3.5">
          <div className="relative overflow-hidden rounded-2xl border border-slate-800 bg-black shadow-2xl">
            <div className="relative aspect-video w-full">
              <video
                ref={videoRef}
                src={getVideoStreamUrl(video.id)}
                controls={!isDrawingZone}
                playsInline
                preload="metadata"
                onPlay={startLoop}
                onPause={() => {
                  stopLoop();
                  drawOverlay();
                }}
                onEnded={() => {
                  stopLoop();
                  drawOverlay();
                }}
                onSeeked={drawOverlay}
                onTimeUpdate={drawOverlay}
                onLoadedMetadata={drawOverlay}
                className="h-full w-full object-contain"
              />
              <canvas
                ref={canvasRef}
                onClick={handleCanvasClick}
                className={`absolute inset-0 h-full w-full ${
                  isDrawingZone ? 'pointer-events-auto cursor-crosshair' : 'pointer-events-none'
                }`}
              />

              {isDrawingZone && (
                <div className="pointer-events-none absolute top-3 left-3 rounded-lg border border-cyan-400/50 bg-slate-950/85 px-3 py-1.5 text-xs font-medium text-cyan-200 backdrop-blur-md">
                  Click video frame to place polygon vertices ({draftPoints.length} placed · min 3)
                </div>
              )}
            </div>
          </div>

          {/* Live Playback Telemetry Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-2 text-xs text-slate-400">
            <div className="flex flex-wrap items-center gap-4">
              <span>
                Time:{' '}
                <strong className="font-mono text-slate-200">
                  {formatTimestampMs(currentMs)}
                </strong>
              </span>
              <span>
                Active boxes:{' '}
                <strong className="font-mono text-cyan-300">{visibleBoxCount}</strong>
              </span>
              {selectedTrackId && (
                <span className="inline-flex items-center gap-1.5 text-cyan-200">
                  Highlighting <strong className="font-mono">{selectedTrackId}</strong>
                  <button
                    type="button"
                    onClick={() => setSelectedTrackId(null)}
                    className="cursor-pointer rounded bg-slate-800 px-1.5 py-0.5 text-[10px] hover:bg-slate-700"
                  >
                    clear
                  </button>
                </span>
              )}
            </div>
            <span className="text-[11px] text-slate-500">
              Anonymous IDs · Observations require human review
            </span>
          </div>

          {/* Overlay, Zone, Interaction & Event Controls */}
          <div className="space-y-3.5 rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowOverlay((prev) => !prev)}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  showOverlay
                    ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-700 bg-slate-800/70 text-slate-300'
                }`}
              >
                {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                Boxes &amp; IDs
              </button>

              <label className="inline-flex cursor-pointer select-none items-center gap-2 rounded-lg border border-slate-700 bg-slate-800/60 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500">
                <input
                  type="checkbox"
                  checked={showPoseSkeleton}
                  onChange={(e) => setShowPoseSkeleton(e.target.checked)}
                  className="h-3.5 w-3.5 accent-emerald-400"
                />
                Toggle Pose Skeleton
              </label>

              <label className="inline-flex cursor-pointer select-none items-center gap-2 rounded-lg border border-slate-700 bg-slate-800/60 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500">
                <input
                  type="checkbox"
                  checked={showZones}
                  onChange={(e) => setShowZones(e.target.checked)}
                  className="h-3.5 w-3.5 accent-sky-400"
                />
                Zones ({zones.length})
              </label>

              <button
                type="button"
                onClick={() => {
                  if (isDrawingZone) {
                    setIsDrawingZone(false);
                    setDraftPoints([]);
                  } else {
                    videoRef.current?.pause();
                    setIsDrawingZone(true);
                    setShowZones(true);
                    setDraftPoints([]);
                  }
                }}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  isDrawingZone
                    ? 'border-sky-400 bg-sky-500/20 text-sky-100'
                    : 'border-slate-700 bg-slate-800/70 text-slate-200 hover:border-sky-500/50'
                }`}
              >
                <Pentagon className="h-3.5 w-3.5" />
                {isDrawingZone ? 'Cancel Draw' : 'Draw Zone'}
              </button>

              <div className="ml-auto flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={analyzing || video.status !== 'completed'}
                  onClick={() => void handleAnalyzeInteractions()}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-emerald-500/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {analyzing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" />
                  )}
                  Analyze Interactions
                </button>

                <button
                  type="button"
                  disabled={reconstructing || video.status !== 'completed'}
                  onClick={() => void handleReconstructEvents()}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/15 px-3 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {reconstructing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Workflow className="h-3.5 w-3.5" />
                  )}
                  Reconstruct Events
                </button>

                <button
                  type="button"
                  disabled={runningAnomaly || video.status !== 'completed'}
                  onClick={() => void handleRunAnomalyDetection()}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {runningAnomaly ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <ShieldAlert className="h-3.5 w-3.5" />
                  )}
                  Run Anomaly Check
                </button>
              </div>
            </div>

            {isDrawingZone && (
              <div className="flex flex-wrap items-center gap-2 rounded-xl border border-sky-500/30 bg-sky-950/30 p-3">
                <input
                  type="text"
                  value={zoneName}
                  onChange={(e) => setZoneName(e.target.value)}
                  placeholder="Zone name (e.g., Shelf S-01)"
                  className="min-w-[180px] flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-sky-400 focus:outline-none"
                />
                <select
                  value={zoneType}
                  onChange={(e) => setZoneType(e.target.value as ZoneType)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white focus:border-sky-400 focus:outline-none"
                >
                  {ZONE_TYPES.map((zt) => (
                    <option key={zt.value} value={zt.value}>
                      {zt.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={draftPoints.length === 0}
                  onClick={() => setDraftPoints((prev) => prev.slice(0, -1))}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                >
                  <Undo2 className="h-3.5 w-3.5" />
                  Undo
                </button>
                <button
                  type="button"
                  disabled={draftPoints.length < 3 || savingZone}
                  onClick={() => void handleSaveZone()}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {savingZone ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Check className="h-3.5 w-3.5" />
                  )}
                  Save Zone
                </button>
              </div>
            )}

            {zones.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3">
                <span className="text-[11px] font-medium text-slate-400">Saved Zones:</span>
                {zones.map((zone) => {
                  const color = getZoneColor(zone.zone_type);
                  return (
                    <span
                      key={zone.id}
                      className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800/60 px-2.5 py-0.5 text-xs text-slate-200"
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: color }}
                      />
                      <span>{zone.name}</span>
                      <span className="text-[10px] text-slate-400">({zone.zone_type})</span>
                      <button
                        type="button"
                        onClick={() => void handleDeleteZone(zone)}
                        title={`Delete ${zone.name}`}
                        className="ml-0.5 cursor-pointer text-slate-400 transition hover:text-rose-400"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </span>
                  );
                })}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800/80 pt-3">
              <div className="flex min-w-[220px] max-w-sm flex-1 items-center gap-3">
                <SlidersHorizontal className="h-4 w-4 shrink-0 text-slate-400" />
                <label htmlFor="conf-slider" className="shrink-0 text-xs font-medium text-slate-300">
                  Min Conf
                </label>
                <input
                  id="conf-slider"
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={minConfidence}
                  onChange={(e) => setMinConfidence(parseFloat(e.target.value))}
                  className="h-1.5 flex-1 cursor-pointer appearance-none rounded-lg bg-slate-700 accent-cyan-400"
                />
                <span className="w-10 text-right font-mono text-xs font-semibold text-cyan-300">
                  {(minConfidence * 100).toFixed(0)}%
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setSelectedClass('all')}
                  className={`cursor-pointer rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                    selectedClass === 'all'
                      ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                      : 'border-slate-700 bg-slate-800/60 text-slate-300 hover:border-slate-500'
                  }`}
                >
                  All ({Array.from(classCounts.values()).reduce((a, b) => a + b, 0)})
                </button>
                {availableClasses.map((cls) => {
                  const color = getClassColor(cls);
                  const count = classCounts.get(cls) ?? 0;
                  const active = selectedClass === cls;
                  return (
                    <button
                      key={cls}
                      type="button"
                      onClick={() => setSelectedClass(active ? 'all' : cls)}
                      className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                        active
                          ? 'border-white/60 bg-slate-800 text-white'
                          : 'border-slate-700 bg-slate-800/40 text-slate-300 hover:border-slate-500'
                      }`}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: color }}
                      />
                      {cls}
                      <span className="font-mono text-[10px] text-slate-400">{count}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Tabbed Sidebar */}
        <aside className="flex max-h-[820px] flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/70">
          <div className="flex overflow-x-auto border-b border-slate-800 bg-slate-900">
            <TabButton
              active={activeTab === 'detections'}
              onClick={() => setActiveTab('detections')}
              icon={<Table2 className="h-3.5 w-3.5" />}
              label="Detections"
              count={filteredTableDetections.length}
            />
            <TabButton
              active={activeTab === 'tracks'}
              onClick={() => setActiveTab('tracks')}
              icon={<Users className="h-3.5 w-3.5" />}
              label="Tracks"
              count={tracks.length}
            />
            <TabButton
              active={activeTab === 'interactions'}
              onClick={() => setActiveTab('interactions')}
              icon={<Activity className="h-3.5 w-3.5" />}
              label="Signals"
              count={interactions.length}
            />
            <TabButton
              active={activeTab === 'events'}
              onClick={() => setActiveTab('events')}
              icon={<CalendarClock className="h-3.5 w-3.5" />}
              label="Events"
              count={events.length}
            />
            <TabButton
              active={activeTab === 'graph'}
              onClick={() => setActiveTab('graph')}
              icon={<GitFork className="h-3.5 w-3.5" />}
              label="Graph"
              count={graph.nodes.length}
            />
            <TabButton
              active={activeTab === 'anomalies'}
              onClick={() => setActiveTab('anomalies')}
              icon={<ShieldAlert className="h-3.5 w-3.5" />}
              label="Flags"
              count={anomalyFlags.length}
            />
          </div>

          <div className="flex-1 overflow-y-auto">
            {activeTab === 'detections' && (
              <>
                {video.status !== 'completed' ? (
                  <EmptyState text="Waiting for tracking & pose processing to finish…" />
                ) : filteredTableDetections.length === 0 ? (
                  <EmptyState text="No detections match the current filters." />
                ) : (
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 z-10 bg-slate-900/95 text-[11px] uppercase tracking-wider text-slate-400 backdrop-blur-sm">
                      <tr className="border-b border-slate-800">
                        <th className="px-2.5 py-2.5 font-medium">Time</th>
                        <th className="px-2.5 py-2.5 font-medium">Track</th>
                        <th className="px-2.5 py-2.5 font-medium">Class</th>
                        <th className="px-2.5 py-2.5 text-right font-medium">Conf</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {displayedRows.map((det) => {
                        const isActive =
                          activeTimestampMs !== null && det.timestamp_ms === activeTimestampMs;
                        const color = getClassColor(det.object_class);
                        return (
                          <tr
                            key={det.id}
                            onClick={() => handleSeekTo(det.timestamp_ms)}
                            className={`cursor-pointer transition ${
                              isActive
                                ? 'bg-cyan-500/15 text-white'
                                : 'text-slate-300 hover:bg-slate-800/70'
                            }`}
                          >
                            <td className="px-2.5 py-2 font-mono text-cyan-300">
                              {formatTimestampMs(det.timestamp_ms)}
                            </td>
                            <td className="px-2.5 py-2 font-mono text-slate-300">
                              {det.track_id ?? '—'}
                            </td>
                            <td className="px-2.5 py-2">
                              <span className="inline-flex items-center gap-1.5">
                                <span
                                  className="h-2 w-2 rounded-full"
                                  style={{ backgroundColor: color }}
                                />
                                {det.object_class}
                              </span>
                            </td>
                            <td className="px-2.5 py-2 text-right font-mono">
                              {(det.confidence * 100).toFixed(0)}%
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </>
            )}

            {activeTab === 'tracks' && (
              <div className="space-y-2 p-3">
                {tracks.length === 0 ? (
                  <EmptyState
                    text={
                      needsPhase2Reprocess
                        ? 'Run Tracking & Pose above to generate persistent track IDs.'
                        : 'No tracked objects found for this video.'
                    }
                  />
                ) : (
                  <>
                    {selectedTrackId && (
                      <button
                        type="button"
                        onClick={() => setSelectedTrackId(null)}
                        className="mb-1 w-full cursor-pointer rounded-lg border border-slate-700 bg-slate-800/60 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800"
                      >
                        Clear highlight ({selectedTrackId})
                      </button>
                    )}
                    {tracks.map((track) => {
                      const active = selectedTrackId === track.track_id;
                      const color = getClassColor(track.object_class);
                      return (
                        <button
                          key={track.id}
                          type="button"
                          onClick={() => {
                            const next = active ? null : track.track_id;
                            setSelectedTrackId(next);
                            handleSeekTo(track.first_seen_ms);
                          }}
                          className={`flex w-full cursor-pointer items-center justify-between rounded-xl border p-3 text-left transition ${
                            active
                              ? 'border-cyan-400 bg-cyan-500/15'
                              : 'border-slate-800 bg-slate-900/60 hover:border-slate-600'
                          }`}
                        >
                          <div>
                            <div className="flex items-center gap-2">
                              <span
                                className="h-2.5 w-2.5 rounded-full"
                                style={{ backgroundColor: color }}
                              />
                              <span className="font-mono text-sm font-semibold text-white">
                                {track.track_id}
                              </span>
                              <span className="text-xs text-slate-400">
                                {track.object_class}
                              </span>
                            </div>
                            <p className="mt-1 font-mono text-[11px] text-slate-400">
                              {formatTimestampMs(track.first_seen_ms)} →{' '}
                              {formatTimestampMs(track.last_seen_ms)}
                            </p>
                          </div>
                          <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                            {track.total_frames}f
                          </span>
                        </button>
                      );
                    })}
                  </>
                )}
              </div>
            )}

            {activeTab === 'interactions' && (
              <div className="space-y-2.5 p-3">
                {interactions.length === 0 ? (
                  <EmptyState
                    text={
                      zones.length === 0
                        ? 'Draw one or more shelf/restricted zones on the video, then click "Analyze Interactions".'
                        : 'No interaction signals recorded yet. Click "Analyze Interactions" to evaluate current zones.'
                    }
                  />
                ) : (
                  interactions.map((item) => {
                    const meta = INTERACTION_META[item.interaction_type];
                    const zone = item.zone_id ? zoneById.get(item.zone_id) : undefined;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => {
                          setSelectedTrackId(item.track_id);
                          handleSeekTo(item.start_ms);
                        }}
                        className={`block w-full cursor-pointer rounded-xl border bg-slate-900/70 p-3 text-left transition ${meta.borderClass}`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span
                            className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${meta.badgeClass}`}
                          >
                            {meta.label}
                          </span>
                          <span className="font-mono text-[11px] text-cyan-300">
                            {formatTimestampMs(item.start_ms)}
                            {item.end_ms > item.start_ms
                              ? `–${formatTimestampMs(item.end_ms)}`
                              : ''}
                          </span>
                        </div>
                        <div className="mt-2 flex items-center gap-2 text-xs">
                          <span className="font-mono font-semibold text-white">
                            {item.track_id}
                          </span>
                          {zone && (
                            <span className="text-slate-400">· {zone.name}</span>
                          )}
                          <span className="ml-auto font-mono text-[11px] text-slate-400">
                            {(item.confidence * 100).toFixed(0)}%
                          </span>
                        </div>
                        <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                          {item.description}
                        </p>
                      </button>
                    );
                  })
                )}
              </div>
            )}

            {activeTab === 'events' && (
              <div className="space-y-3 p-3">
                {events.length === 0 ? (
                  <EmptyState text='No events reconstructed yet. Draw zones, click "Analyze Interactions", then click "Reconstruct Events".' />
                ) : (
                  events.map((event) => {
                    const meta = EVENT_META[event.event_type];
                    return (
                      <div
                        key={event.id}
                        className={`space-y-3 rounded-xl border bg-slate-900/80 p-3.5 ${meta.borderClass}`}
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="space-y-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono text-sm font-bold text-white">
                                {event.event_code}
                              </span>
                              <span
                                className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-medium ${meta.badgeClass}`}
                              >
                                {meta.label}
                              </span>
                            </div>
                            <span className="inline-block rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                              Review: {event.review_status.replace(/_/g, ' ')}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              const p = event.participants.find(
                                (x) => x.relationship_type === 'INVOLVES_PERSON'
                              );
                              if (p) setSelectedTrackId(p.track_id);
                              handleSeekTo(event.start_ms);
                            }}
                            className="cursor-pointer rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 font-mono text-[11px] text-cyan-300 hover:bg-cyan-500/20"
                          >
                            {formatTimestampMs(event.start_ms)}–{formatTimestampMs(event.end_ms)}
                          </button>
                        </div>

                        <p className="text-xs leading-relaxed text-slate-300">
                          {event.description}
                        </p>

                        {/* Step-by-step chronological breakdown */}
                        {event.steps.length > 0 && (
                          <div className="space-y-1.5 border-t border-slate-800/80 pt-2.5">
                            <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                              Timeline Steps
                            </p>
                            {event.steps.map((step) => (
                              <button
                                key={step.interaction_id}
                                type="button"
                                onClick={() => {
                                  setSelectedTrackId(step.track_id);
                                  handleSeekTo(step.start_ms);
                                }}
                                className="flex w-full cursor-pointer items-start gap-2 rounded-lg border border-slate-800/80 bg-slate-950/60 px-2.5 py-2 text-left text-[11px] transition hover:border-cyan-500/40"
                              >
                                <span className="shrink-0 font-mono text-cyan-300">
                                  {formatTimestampMs(step.start_ms)}
                                </span>
                                <div className="min-w-0 flex-1">
                                  <div className="flex flex-wrap items-center gap-1.5">
                                    <span className="font-medium text-slate-200">
                                      {INTERACTION_META[step.interaction_type].label}
                                    </span>
                                    <span
                                      className={`rounded px-1.5 py-0.2 text-[9px] font-semibold uppercase ${
                                        step.observation_kind === 'observed'
                                          ? 'bg-emerald-500/15 text-emerald-300'
                                          : 'bg-amber-500/15 text-amber-300'
                                      }`}
                                    >
                                      {step.observation_kind === 'observed'
                                        ? 'Observed'
                                        : 'Inferred Candidate'}
                                    </span>
                                  </div>
                                  <p className="mt-0.5 text-[10px] text-slate-400">
                                    {step.description}
                                  </p>
                                </div>
                              </button>
                            ))}
                          </div>
                        )}

                        {/* Evidence Frame Thumbnails + Stage 2 VLM Button */}
                        <div className="space-y-2 border-t border-slate-800/80 pt-2.5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                              Evidence Frames
                            </p>
                            <button
                              type="button"
                              disabled={verifyingEventId !== null}
                              onClick={() => void handleVerifyEventWithVLM(event.id, event.event_code)}
                              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-violet-500/50 bg-violet-500/15 px-2.5 py-1 text-[11px] font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:cursor-not-allowed disabled:opacity-50"
                            >
                              {verifyingEventId === event.id ? (
                                <>
                                  <Loader2 className="h-3 w-3 animate-spin" />
                                  Verifying grid…
                                </>
                              ) : (
                                <>
                                  <ScanSearch className="h-3 w-3" />
                                  {event.vlm_verification ? 'Re-verify with VLM' : 'Verify with VLM'}
                                </>
                              )}
                            </button>
                          </div>

                          {event.evidence.length > 0 && (
                            <div className="grid grid-cols-3 gap-2">
                              {event.evidence.map((ev) => {
                                const imgUrl = resolveApiUrl(ev.image_url);
                                return (
                                  <div key={ev.id} className="group space-y-1">
                                    <button
                                      type="button"
                                      onClick={() => {
                                        handleSeekTo(ev.timestamp_ms);
                                        setEvidencePreview({
                                          url: imgUrl,
                                          title: `${event.event_code} · ${ev.evidence_type.replace('_', ' ')} (${formatTimestampMs(ev.timestamp_ms)})`,
                                        });
                                      }}
                                      className="block w-full cursor-pointer overflow-hidden rounded-lg border border-slate-700 bg-black transition group-hover:border-emerald-400"
                                    >
                                      <img
                                        src={imgUrl}
                                        alt={`${event.event_code} ${ev.evidence_type}`}
                                        className="aspect-video w-full object-cover"
                                      />
                                    </button>
                                    <div className="flex items-center justify-between text-[10px] text-slate-400">
                                      <span className="truncate">
                                        {ev.evidence_type.replace('_frame', '')}
                                      </span>
                                      <span className="font-mono text-emerald-300">
                                        {formatTimestampMs(ev.timestamp_ms)}
                                      </span>
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          )}

                          {/* Stage 2 VLM Verification Card */}
                          {event.vlm_verification && (
                            <div
                              className={`space-y-2 rounded-xl border p-2.5 text-[11px] ${
                                event.vlm_verification.vlm_status === 'verified'
                                  ? event.vlm_verification.item_placed_into_clothing_or_bag === true
                                    ? 'border-rose-500/40 bg-rose-950/25'
                                    : 'border-emerald-500/35 bg-emerald-950/20'
                                  : event.vlm_verification.vlm_status === 'unavailable'
                                    ? 'border-amber-500/35 bg-amber-950/20'
                                    : 'border-slate-700 bg-slate-950/60'
                              }`}
                            >
                              <div className="flex flex-wrap items-center justify-between gap-1.5">
                                <span className="text-[10px] font-semibold uppercase tracking-wider text-violet-200">
                                  Stage 2 VLM Verification
                                </span>
                                <span
                                  className={`rounded-full border px-2 py-0.5 text-[9px] font-semibold uppercase ${
                                    event.vlm_verification.vlm_status === 'verified'
                                      ? 'border-violet-400/40 bg-violet-500/20 text-violet-200'
                                      : event.vlm_verification.vlm_status === 'unavailable'
                                        ? 'border-amber-400/40 bg-amber-500/20 text-amber-200'
                                        : 'border-slate-600 bg-slate-800 text-slate-300'
                                  }`}
                                >
                                  {event.vlm_verification.vlm_status.replace(/_/g, ' ')}
                                </span>
                              </div>

                              {event.vlm_verification.vlm_status === 'verified' && (
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span
                                    className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[10px] font-semibold ${
                                      event.vlm_verification.item_placed_into_clothing_or_bag === true
                                        ? 'border-rose-500/45 bg-rose-500/20 text-rose-200'
                                        : event.vlm_verification.item_placed_into_clothing_or_bag === false
                                          ? 'border-emerald-500/45 bg-emerald-500/20 text-emerald-200'
                                          : 'border-slate-600 bg-slate-800 text-slate-200'
                                    }`}
                                  >
                                    Placed in clothing/bag:{' '}
                                    {event.vlm_verification.item_placed_into_clothing_or_bag === true
                                      ? 'YES'
                                      : event.vlm_verification.item_placed_into_clothing_or_bag === false
                                        ? 'NO'
                                        : 'UNCLEAR'}
                                  </span>

                                  {event.vlm_verification.location_on_body && (
                                    <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-200">
                                      Location:{' '}
                                      <strong className="font-mono text-cyan-300">
                                        {event.vlm_verification.location_on_body}
                                      </strong>
                                    </span>
                                  )}
                                </div>
                              )}

                              <p className="leading-relaxed text-slate-300">
                                {event.vlm_verification.confidence_note}
                              </p>

                              {event.vlm_verification.evidence_frames.length > 0 && (
                                <div className="flex flex-wrap items-center gap-1">
                                  <span className="mr-1 text-[10px] text-slate-400">Frames:</span>
                                  {event.vlm_verification.evidence_frames.map((frameNum) => {
                                    const ts =
                                      event.vlm_verification?.grid_timestamps_ms?.[frameNum - 1];
                                    return (
                                      <button
                                        key={frameNum}
                                        type="button"
                                        onClick={() => {
                                          if (typeof ts === 'number') handleSeekTo(ts);
                                        }}
                                        title={
                                          typeof ts === 'number'
                                            ? `Seek to ${formatTimestampMs(ts)}`
                                            : undefined
                                        }
                                        className="cursor-pointer rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300 hover:bg-cyan-500/20"
                                      >
                                        F{frameNum}
                                        {typeof ts === 'number' ? ` ${formatTimestampMs(ts)}` : ''}
                                      </button>
                                    );
                                  })}
                                </div>
                              )}

                              <p className="font-mono text-[9px] text-slate-500">
                                Model: {event.vlm_verification.model}
                                {event.vlm_verification.verified_at
                                  ? ` · ${new Date(event.vlm_verification.verified_at).toLocaleTimeString()}`
                                  : ''}
                              </p>
                            </div>
                          )}
                        </div>

                        <button
                          type="button"
                          onClick={() => {
                            setGraphEventFilter(event.event_code);
                            setGraphTrackFilter('');
                            setActiveTab('graph');
                            setGraphExpanded(true);
                          }}
                          className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-cyan-300 hover:text-cyan-200"
                        >
                          <GitFork className="h-3.5 w-3.5" />
                          Inspect {event.event_code} in Event Graph
                        </button>
                      </div>
                    );
                  })
                )}
              </div>
            )}

            {activeTab === 'graph' && (
              <div className="space-y-2.5 p-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-300">
                    Event Relationship Graph
                  </span>
                  <button
                    type="button"
                    onClick={() => setGraphExpanded((prev) => !prev)}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:border-cyan-500/50"
                  >
                    {graphExpanded ? (
                      <>
                        <Minimize2 className="h-3 w-3" /> Collapse
                      </>
                    ) : (
                      <>
                        <Maximize2 className="h-3 w-3" /> Expand Below
                      </>
                    )}
                  </button>
                </div>
                <EventGraphView
                  graph={graph}
                  events={events}
                  tracks={tracks}
                  eventFilter={graphEventFilter}
                  trackFilter={graphTrackFilter}
                  onEventFilterChange={setGraphEventFilter}
                  onTrackFilterChange={setGraphTrackFilter}
                  onSeekTo={handleSeekTo}
                  onPreviewEvidence={(url, title) => setEvidencePreview({ url, title })}
                  compact
                />
              </div>
            )}

            {activeTab === 'anomalies' && (
              <div className="space-y-3 p-3">
                {/* Rules Configuration */}
                <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                      Anomaly Rules ({anomalyRules.length})
                    </span>
                    <button
                      type="button"
                      disabled={runningAnomaly || video.status !== 'completed'}
                      onClick={() => void handleRunAnomalyDetection()}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-1 text-[10px] font-semibold text-amber-200 hover:bg-amber-500/25 disabled:opacity-50"
                    >
                      {runningAnomaly && <Loader2 className="h-3 w-3 animate-spin" />}
                      Run Rules
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <select
                      value={newRuleType}
                      onChange={(e) =>
                        setNewRuleType(e.target.value as 'restricted_area_entry' | 'unattended_object')
                      }
                      className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-[11px] text-white focus:border-amber-400 focus:outline-none"
                    >
                      <option value="restricted_area_entry">Restricted Area Entry</option>
                      <option value="unattended_object">Unattended Object</option>
                    </select>
                    {newRuleType === 'unattended_object' && (
                      <input
                        type="number"
                        min={1}
                        step={1}
                        value={newRuleDurationSec}
                        onChange={(e) => setNewRuleDurationSec(e.target.value)}
                        title="Unattended duration threshold (seconds)"
                        className="w-16 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 font-mono text-[11px] text-white focus:border-amber-400 focus:outline-none"
                        placeholder="sec"
                      />
                    )}
                    <button
                      type="button"
                      disabled={savingRule}
                      onClick={() => void handleAddAnomalyRule()}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-amber-500 px-2.5 py-1.5 text-[11px] font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-50"
                    >
                      <Plus className="h-3 w-3" />
                      Add
                    </button>
                  </div>

                  {anomalyRules.length === 0 ? (
                    <p className="text-[11px] text-slate-500">
                      No rules yet. Add Restricted Area Entry (uses your restricted zones) or Unattended Object (checks bags/suitcases).
                    </p>
                  ) : (
                    <div className="space-y-1.5">
                      {anomalyRules.map((rule) => {
                        const durMs =
                          typeof rule.config_json?.unattended_duration_ms === 'number'
                            ? rule.config_json.unattended_duration_ms
                            : null;
                        return (
                          <div
                            key={rule.id}
                            className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-[11px]"
                          >
                            <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
                              <input
                                type="checkbox"
                                checked={rule.enabled}
                                onChange={() => void handleToggleAnomalyRule(rule)}
                                className="h-3.5 w-3.5 accent-amber-400"
                              />
                              <span
                                className={`truncate ${
                                  rule.enabled ? 'text-slate-200' : 'text-slate-500 line-through'
                                }`}
                              >
                                {rule.rule_type.replace(/_/g, ' ')}
                                {durMs !== null ? ` (>=${Math.round(durMs / 1000)}s)` : ''}
                              </span>
                            </label>
                            <button
                              type="button"
                              onClick={() => void handleDeleteAnomalyRule(rule.id)}
                              title="Delete rule"
                              className="cursor-pointer text-slate-500 transition hover:text-rose-400"
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Review-Priority Flags */}
                <p className="text-[10px] leading-relaxed text-slate-500">
                  Priority score indicates human review urgency only — never probability of intent or theft.
                </p>

                {anomalyFlags.length === 0 ? (
                  <EmptyState text='No anomaly flags generated yet. Enable a rule above and click "Run Rules".' />
                ) : (
                  <div className="space-y-2.5">
                    {anomalyFlags.map((flag) => (
                      <div
                        key={flag.id}
                        className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-xs"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span
                              className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase ${SEVERITY_BADGE_CLASS[flag.severity]}`}
                            >
                              {flag.severity}
                            </span>
                            <span className="font-mono text-[11px] font-semibold text-white">
                              Priority {(flag.priority_score * 100).toFixed(0)}%
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              if (flag.track_id) setSelectedTrackId(flag.track_id);
                              handleSeekTo(flag.start_ms);
                            }}
                            className="cursor-pointer rounded bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] text-cyan-300 hover:bg-cyan-500/25"
                          >
                            {formatTimestampMs(flag.start_ms)}
                            {flag.end_ms > flag.start_ms ? `–${formatTimestampMs(flag.end_ms)}` : ''}
                          </button>
                        </div>

                        <div className="flex flex-wrap items-center gap-2 text-[11px]">
                          {flag.track_id && (
                            <span className="font-mono font-semibold text-slate-200">
                              {flag.track_id}
                            </span>
                          )}
                          <span
                            className={`inline-flex rounded border px-1.5 py-0.5 text-[9px] font-medium uppercase ${FLAG_REVIEW_BADGE_CLASS[flag.review_status]}`}
                          >
                            {flag.review_status}
                          </span>
                        </div>

                        <p className="text-[11px] leading-relaxed text-slate-300">
                          {flag.description}
                        </p>

                        <div className="flex flex-wrap gap-1.5 border-t border-slate-800/80 pt-2">
                          <button
                            type="button"
                            onClick={() => void handleUpdateFlagReview(flag.id, 'acknowledged')}
                            className={`cursor-pointer rounded-md border px-2 py-1 text-[10px] font-medium transition ${
                              flag.review_status === 'acknowledged'
                                ? 'border-emerald-400 bg-emerald-500/25 text-emerald-100'
                                : 'border-slate-700 bg-slate-800 text-slate-300 hover:border-emerald-500/40'
                            }`}
                          >
                            Acknowledge
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleUpdateFlagReview(flag.id, 'dismissed')}
                            className={`cursor-pointer rounded-md border px-2 py-1 text-[10px] font-medium transition ${
                              flag.review_status === 'dismissed'
                                ? 'border-slate-500 bg-slate-700 text-white'
                                : 'border-slate-700 bg-slate-800 text-slate-300 hover:border-slate-500'
                            }`}
                          >
                            Dismiss
                          </button>
                          {flag.review_status !== 'unreviewed' && (
                            <button
                              type="button"
                              onClick={() => void handleUpdateFlagReview(flag.id, 'unreviewed')}
                              className="cursor-pointer rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] text-slate-400 hover:text-white"
                            >
                              Reset
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {activeTab === 'detections' &&
            !showAllRows &&
            filteredTableDetections.length > MAX_RENDERED_TABLE_ROWS && (
              <div className="border-t border-slate-800 bg-slate-900 p-2.5 text-center">
                <button
                  type="button"
                  onClick={() => setShowAllRows(true)}
                  className="cursor-pointer rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
                >
                  Show all {filteredTableDetections.length.toLocaleString()} rows
                </button>
              </div>
            )}
        </aside>
      </div>

      {/* Expanded Full-Width Event Relationship Graph Panel */}
      {graphExpanded && (
        <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <GitFork className="h-4 w-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-white">
                Event Relationship Graph (NetworkX)
              </h2>
            </div>
            <button
              type="button"
              onClick={() => setGraphExpanded(false)}
              className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-700"
            >
              <Minimize2 className="h-3.5 w-3.5" /> Close
            </button>
          </div>
          <EventGraphView
            graph={graph}
            events={events}
            tracks={tracks}
            eventFilter={graphEventFilter}
            trackFilter={graphTrackFilter}
            onEventFilterChange={setGraphEventFilter}
            onTrackFilterChange={setGraphTrackFilter}
            onSeekTo={handleSeekTo}
            onPreviewEvidence={(url, title) => setEvidencePreview({ url, title })}
          />
        </section>
      )}

      {/* Evidence Snapshot Lightbox Modal */}
      {evidencePreview && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
          onClick={() => setEvidencePreview(null)}
        >
          <div
            className="max-w-3xl overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
              <span className="text-xs font-medium text-white">{evidencePreview.title}</span>
              <button
                type="button"
                onClick={() => setEvidencePreview(null)}
                className="cursor-pointer rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <img
              src={evidencePreview.url}
              alt={evidencePreview.title}
              className="max-h-[75vh] w-full object-contain bg-black"
            />
          </div>
        </div>
      )}
      {/* Delete confirmation modal */}
      {deleteConfirmOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget && !deletingVideo) setDeleteConfirmOpen(false);
          }}
        >
          <div
            className="w-full max-w-sm rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-xl bg-rose-500/10 text-rose-400">
                <Trash2 className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-base font-semibold text-white">Delete video?</h3>
                <p className="mt-1 text-xs text-slate-400">
                  This will permanently remove '{video?.filename}' and all associated
                  detections, tracks, events, and evidence from the database and disk.
                  This action cannot be undone.
                </p>
              </div>
            </div>

            {deleteError && (
              <p className="mt-3 text-xs font-medium text-rose-400">{deleteError}</p>
            )}

            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setDeleteConfirmOpen(false)}
                disabled={deletingVideo}
                className="cursor-pointer rounded-lg border border-slate-700 px-3.5 py-2 text-sm font-medium text-slate-300 transition hover:bg-slate-800 disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleDeleteVideo}
                disabled={deletingVideo}
                className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-rose-600 px-3.5 py-2 text-sm font-medium text-white transition hover:bg-rose-700 disabled:opacity-50"
              >
                {deletingVideo ? 'Deleting...' : 'Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function TabButton({
  active,
  onClick,
  icon,
  label,
  count,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
  count: number;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex shrink-0 cursor-pointer items-center justify-center gap-1 border-b-2 px-2.5 py-2.5 text-[11px] font-medium transition ${
        active
          ? 'border-cyan-400 bg-slate-900 text-cyan-200'
          : 'border-transparent text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'
      }`}
    >
      {icon}
      <span>{label}</span>
      <span className="rounded bg-slate-800 px-1 py-0.5 font-mono text-[10px] text-slate-300">
        {count}
      </span>
    </button>
  );
}

function EmptyState({ text }: { text: string }) {
  return (
    <div className="flex h-44 items-center justify-center px-6 text-center text-xs leading-relaxed text-slate-500">
      {text}
    </div>
  );
}

function MetaPill({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1">
      <span className="text-slate-500">{label}: </span>
      <span className="font-medium text-slate-200">{value}</span>
    </div>
  );
}
