import type { EventType, GraphNodeType, InteractionType, ZoneType } from './types';

export const CLASS_COLORS: Record<string, string> = {
  person: '#22d3ee',       // cyan-400
  backpack: '#a78bfa',     // violet-400
  handbag: '#f472b6',      // pink-400
  suitcase: '#fb923c',     // orange-400
  'cell phone': '#34d399', // emerald-400
  laptop: '#facc15',       // yellow-400
};

export function getClassColor(className: string): string {
  return CLASS_COLORS[className] ?? '#38bdf8';
}

export const ZONE_COLORS: Record<ZoneType, string> = {
  shelf: '#38bdf8',      // sky-400
  restricted: '#fb7185', // rose-400
  checkout: '#34d399',   // emerald-400
  entrance: '#fbbf24',   // amber-400
  exit: '#c084fc',       // purple-400
};

export function getZoneColor(zoneType: ZoneType): string {
  return ZONE_COLORS[zoneType] ?? '#38bdf8';
}

export const ZONE_TYPES: { value: ZoneType; label: string }[] = [
  { value: 'shelf', label: 'Shelf' },
  { value: 'restricted', label: 'Restricted' },
  { value: 'checkout', label: 'Checkout' },
  { value: 'entrance', label: 'Entrance' },
  { value: 'exit', label: 'Exit' },
];

export const INTERACTION_META: Record<
  InteractionType,
  { label: string; badgeClass: string; borderClass: string }
> = {
  zone_entry: {
    label: 'Zone Entry',
    badgeClass: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
    borderClass: 'border-slate-800 hover:border-sky-500/40',
  },
  zone_exit: {
    label: 'Zone Exit',
    badgeClass: 'bg-slate-700/50 text-slate-300 border-slate-600/50',
    borderClass: 'border-slate-800 hover:border-slate-600',
  },
  hand_near_shelf: {
    label: 'Hand Near Shelf',
    badgeClass: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
    borderClass: 'border-slate-800 hover:border-amber-500/40',
  },
  hand_near_torso_concealment_candidate: {
    label: 'Torso Motion Candidate',
    badgeClass: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
    borderClass: 'border-rose-500/30 hover:border-rose-400/60',
  },
};

export const EVENT_META: Record<
  EventType,
  { label: string; badgeClass: string; borderClass: string }
> = {
  potential_concealment_sequence: {
    label: 'Potential Concealment Sequence',
    badgeClass: 'bg-rose-500/15 text-rose-200 border-rose-500/40',
    borderClass: 'border-rose-500/35',
  },
  vlm_concealment_candidate: {
    label: 'VLM Concealment Candidate',
    badgeClass: 'bg-violet-500/15 text-violet-200 border-violet-500/40',
    borderClass: 'border-violet-500/35',
  },
  restricted_zone_entry: {
    label: 'Restricted Zone Entry',
    badgeClass: 'bg-amber-500/15 text-amber-200 border-amber-500/40',
    borderClass: 'border-amber-500/35',
  },
  shelf_interaction_sequence: {
    label: 'Shelf Interaction Sequence',
    badgeClass: 'bg-sky-500/15 text-sky-200 border-sky-500/40',
    borderClass: 'border-sky-500/30',
  },
  general_activity_sequence: {
    label: 'General Activity Sequence',
    badgeClass: 'bg-slate-700/60 text-slate-200 border-slate-600/60',
    borderClass: 'border-slate-800',
  },
};

export const GRAPH_NODE_COLORS: Record<
  GraphNodeType,
  { fill: string; stroke: string; text: string; label: string }
> = {
  video: { fill: '#1e293b', stroke: '#94a3b8', text: '#f1f5f9', label: 'Video' },
  event: { fill: '#4c0519', stroke: '#fb7185', text: '#ffe4e6', label: 'Event' },
  person: { fill: '#083344', stroke: '#22d3ee', text: '#cffafe', label: 'Person' },
  interaction: { fill: '#451a03', stroke: '#fbbf24', text: '#fef3c7', label: 'Interaction' },
  zone: { fill: '#0c4a6e', stroke: '#38bdf8', text: '#e0f2fe', label: 'Zone / Shelf' },
  evidence: { fill: '#064e3b', stroke: '#34d399', text: '#d1fae5', label: 'Evidence' },
};

// COCO 17 pose skeleton edges [startIndex, endIndex, group]
export const POSE_EDGES: ReadonlyArray<[number, number, 'torso' | 'arm' | 'leg' | 'head']> = [
  [0, 1, 'head'],
  [0, 2, 'head'],
  [1, 3, 'head'],
  [2, 4, 'head'],
  [5, 6, 'torso'],
  [5, 11, 'torso'],
  [6, 12, 'torso'],
  [11, 12, 'torso'],
  [5, 7, 'arm'],
  [7, 9, 'arm'],
  [6, 8, 'arm'],
  [8, 10, 'arm'],
  [11, 13, 'leg'],
  [13, 15, 'leg'],
  [12, 14, 'leg'],
  [14, 16, 'leg'],
];

export const POSE_EDGE_COLORS: Record<'torso' | 'arm' | 'leg' | 'head', string> = {
  torso: '#facc15',
  arm: '#34d399',
  leg: '#60a5fa',
  head: '#e2e8f0',
};

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds) || seconds < 0) {
    return '—';
  }
  const totalSec = Math.floor(seconds);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  const hrs = Math.floor(mins / 60);
  if (hrs > 0) {
    return `${hrs}:${String(mins % 60).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function formatTimestampMs(ms: number): string {
  const totalSec = Math.floor(Math.max(0, ms) / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  const tenths = Math.floor((Math.max(0, ms) % 1000) / 100);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`;
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}
