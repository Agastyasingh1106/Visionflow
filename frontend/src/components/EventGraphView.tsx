import { useMemo, useState } from 'react';
import { Clock, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import { resolveApiUrl } from '../api';
import type {
  EventItem,
  GraphNodeItem,
  GraphNodeType,
  GraphResponse,
  TrackedObjectItem,
} from '../types';
import { formatTimestampMs, GRAPH_NODE_COLORS } from '../utils';

interface EventGraphViewProps {
  graph: GraphResponse;
  events: EventItem[];
  tracks: TrackedObjectItem[];
  eventFilter: string;
  trackFilter: string;
  onEventFilterChange: (value: string) => void;
  onTrackFilterChange: (value: string) => void;
  onSeekTo: (timestampMs: number) => void;
  onPreviewEvidence?: (url: string, title: string) => void;
  compact?: boolean;
}

const COLUMN_ORDER: GraphNodeType[] = [
  'video',
  'event',
  'person',
  'interaction',
  'zone',
  'evidence',
];

const NODE_W = 148;
const NODE_H = 54;
const COL_GAP = 220;
const ROW_GAP = 86;
const PAD_X = 48;
const PAD_Y = 48;

interface PositionedNode {
  node: GraphNodeItem;
  x: number;
  y: number;
}

export function EventGraphView({
  graph,
  events,
  tracks,
  eventFilter,
  trackFilter,
  onEventFilterChange,
  onTrackFilterChange,
  onSeekTo,
  onPreviewEvidence,
  compact = false,
}: EventGraphViewProps) {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [zoom, setZoom] = useState<number>(compact ? 0.78 : 0.95);

  const layout = useMemo(() => {
    const columns = new Map<GraphNodeType, GraphNodeItem[]>();
    for (const type of COLUMN_ORDER) columns.set(type, []);
    for (const node of graph.nodes) {
      const list = columns.get(node.node_type);
      if (list) list.push(node);
    }

    const activeCols = COLUMN_ORDER.filter((t) => (columns.get(t)?.length ?? 0) > 0);
    const maxRows = Math.max(1, ...activeCols.map((t) => columns.get(t)?.length ?? 0));
    const totalW = Math.max(640, PAD_X * 2 + (activeCols.length - 1) * COL_GAP + NODE_W);
    const totalH = Math.max(260, PAD_Y * 2 + (maxRows - 1) * ROW_GAP + NODE_H);

    const posMap = new Map<string, PositionedNode>();
    activeCols.forEach((type, colIdx) => {
      const list = columns.get(type) ?? [];
      list.sort((a, b) => a.id.localeCompare(b.id));
      const colHeight = (list.length - 1) * ROW_GAP + NODE_H;
      const startY = (totalH - colHeight) / 2;
      const x = PAD_X + colIdx * COL_GAP;
      list.forEach((node, rowIdx) => {
        posMap.set(node.id, { node, x, y: startY + rowIdx * ROW_GAP });
      });
    });

    return { posMap, totalW, totalH };
  }, [graph.nodes]);

  const connected = useMemo(() => {
    if (!selectedNodeId) return { nodes: new Set<string>(), edges: new Set<string>() };
    const nodes = new Set<string>([selectedNodeId]);
    const edges = new Set<string>();
    for (const edge of graph.edges) {
      if (edge.source === selectedNodeId || edge.target === selectedNodeId) {
        edges.add(edge.id);
        nodes.add(edge.source);
        nodes.add(edge.target);
      }
    }
    return { nodes, edges };
  }, [graph.edges, selectedNodeId]);

  const selectedNode = selectedNodeId
    ? layout.posMap.get(selectedNodeId)?.node ?? null
    : null;

  const selectedEdges = useMemo(() => {
    if (!selectedNodeId) return [];
    return graph.edges.filter(
      (e) => e.source === selectedNodeId || e.target === selectedNodeId
    );
  }, [graph.edges, selectedNodeId]);

  return (
    <div className="space-y-3">
      {/* Filter & Zoom Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={eventFilter}
            onChange={(e) => {
              setSelectedNodeId(null);
              onEventFilterChange(e.target.value);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
          >
            <option value="">All Events</option>
            {events.map((ev) => (
              <option key={ev.id} value={ev.event_code}>
                {ev.event_code} ({ev.event_type.replace(/_/g, ' ')})
              </option>
            ))}
          </select>

          <select
            value={trackFilter}
            onChange={(e) => {
              setSelectedNodeId(null);
              onTrackFilterChange(e.target.value);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
          >
            <option value="">All Tracks</option>
            {tracks.map((tr) => (
              <option key={tr.id} value={tr.track_id}>
                {tr.track_id} ({tr.object_class})
              </option>
            ))}
          </select>

          <span className="font-mono text-[11px] text-slate-400">
            {graph.nodes.length} nodes · {graph.edges.length} edges
          </span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.45, Number((z - 0.15).toFixed(2))))}
            title="Zoom out"
            className="cursor-pointer rounded border border-slate-700 bg-slate-800 p-1 text-slate-300 hover:bg-slate-700"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="w-10 text-center font-mono text-[11px] text-slate-300">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(1.6, Number((z + 0.15).toFixed(2))))}
            title="Zoom in"
            className="cursor-pointer rounded border border-slate-700 bg-slate-800 p-1 text-slate-300 hover:bg-slate-700"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(compact ? 0.78 : 0.95);
              setSelectedNodeId(null);
            }}
            title="Reset view"
            className="cursor-pointer rounded border border-slate-700 bg-slate-800 p-1 text-slate-300 hover:bg-slate-700"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-3 px-1 text-[11px] text-slate-400">
        {COLUMN_ORDER.map((type) => (
          <span key={type} className="inline-flex items-center gap-1.5">
            <span
              className="h-2.5 w-2.5 rounded-sm border"
              style={{
                backgroundColor: GRAPH_NODE_COLORS[type].fill,
                borderColor: GRAPH_NODE_COLORS[type].stroke,
              }}
            />
            {GRAPH_NODE_COLORS[type].label}
          </span>
        ))}
      </div>

      {/* Interactive SVG Canvas */}
      <div
        className={`overflow-auto rounded-2xl border border-slate-800 bg-slate-950/90 ${
          compact ? 'max-h-[400px]' : 'max-h-[560px]'
        }`}
      >
        {graph.nodes.length === 0 ? (
          <div className="flex h-52 items-center justify-center px-6 text-center text-xs text-slate-500">
            No graph nodes yet. Reconstruct events after analyzing interactions to populate the Event Relationship Graph.
          </div>
        ) : (
          <svg
            width={layout.totalW * zoom}
            height={layout.totalH * zoom}
            viewBox={`0 0 ${layout.totalW} ${layout.totalH}`}
            className="block select-none"
            onClick={() => setSelectedNodeId(null)}
          >
            <defs>
              <marker
                id="vf-arrow"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b" />
              </marker>
              <marker
                id="vf-arrow-active"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 0 L 10 5 L 0 10 z" fill="#22d3ee" />
              </marker>
            </defs>

            {/* Directed Edges */}
            {graph.edges.map((edge) => {
              const src = layout.posMap.get(edge.source);
              const dst = layout.posMap.get(edge.target);
              if (!src || !dst) return null;

              const forward = src.x <= dst.x;
              const x1 = forward ? src.x + NODE_W : src.x;
              const y1 = src.y + NODE_H / 2;
              const x2 = forward ? dst.x : dst.x + NODE_W;
              const y2 = dst.y + NODE_H / 2;
              const dx = Math.max(40, Math.abs(x2 - x1) * 0.45);
              const cx1 = forward ? x1 + dx : x1 - dx;
              const cx2 = forward ? x2 - dx : x2 + dx;
              const d = `M ${x1} ${y1} C ${cx1} ${y1}, ${cx2} ${y2}, ${x2} ${y2}`;

              const isActive = connected.edges.has(edge.id);
              const dimmed = selectedNodeId !== null && !isActive;

              const midX = (x1 + x2) / 2;
              const midY = (y1 + y2) / 2;

              return (
                <g key={edge.id} opacity={dimmed ? 0.14 : 1}>
                  <path
                    d={d}
                    fill="none"
                    stroke={isActive ? '#22d3ee' : '#475569'}
                    strokeWidth={isActive ? 2.2 : 1.4}
                    markerEnd={isActive ? 'url(#vf-arrow-active)' : 'url(#vf-arrow)'}
                  />
                  {(isActive || graph.edges.length <= 24) && (
                    <g transform={`translate(${midX}, ${midY})`}>
                      <rect
                        x={-edge.relationship.length * 3.1 - 5}
                        y={-9}
                        width={edge.relationship.length * 6.2 + 10}
                        height={16}
                        rx={4}
                        fill="#0f172a"
                        stroke={isActive ? '#22d3ee' : '#334155'}
                        strokeWidth={0.8}
                      />
                      <text
                        textAnchor="middle"
                        dominantBaseline="middle"
                        fontSize={8.5}
                        fontFamily="ui-monospace, monospace"
                        fill={isActive ? '#cffafe' : '#94a3b8'}
                      >
                        {edge.relationship}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}

            {/* Nodes */}
            {Array.from(layout.posMap.values()).map(({ node, x, y }) => {
              const style = GRAPH_NODE_COLORS[node.node_type];
              const isSelected = selectedNodeId === node.id;
              const isConnected = connected.nodes.has(node.id);
              const dimmed = selectedNodeId !== null && !isConnected;

              return (
                <g
                  key={node.id}
                  transform={`translate(${x}, ${y})`}
                  opacity={dimmed ? 0.25 : 1}
                  className="cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedNodeId((prev) => (prev === node.id ? null : node.id));
                  }}
                >
                  <rect
                    width={NODE_W}
                    height={NODE_H}
                    rx={10}
                    fill={style.fill}
                    stroke={isSelected ? '#ffffff' : style.stroke}
                    strokeWidth={isSelected ? 2.6 : 1.5}
                  />
                  <text
                    x={12}
                    y={21}
                    fontSize={12.5}
                    fontWeight={700}
                    fontFamily="ui-monospace, monospace"
                    fill={style.text}
                  >
                    {node.label}
                  </text>
                  <text
                    x={NODE_W - 10}
                    y={20}
                    textAnchor="end"
                    fontSize={8.5}
                    fill={style.stroke}
                    fontWeight={600}
                  >
                    {style.label.toUpperCase()}
                  </text>
                  <text
                    x={12}
                    y={39}
                    fontSize={10}
                    fill="#cbd5e1"
                  >
                    {(node.subtitle ?? '').slice(0, 22)}
                    {(node.subtitle?.length ?? 0) > 22 ? '…' : ''}
                  </text>
                </g>
              );
            })}
          </svg>
        )}
      </div>

      {/* Selected Node Inspector */}
      {selectedNode && (
        <div className="rounded-xl border border-cyan-500/35 bg-slate-900/90 p-3.5 text-xs">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-bold text-white">
                  {selectedNode.label}
                </span>
                <span
                  className="rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase"
                  style={{
                    backgroundColor: GRAPH_NODE_COLORS[selectedNode.node_type].fill,
                    borderColor: GRAPH_NODE_COLORS[selectedNode.node_type].stroke,
                    color: GRAPH_NODE_COLORS[selectedNode.node_type].text,
                  }}
                >
                  {GRAPH_NODE_COLORS[selectedNode.node_type].label}
                </span>
                {selectedNode.timestamp_ms != null && (
                  <button
                    type="button"
                    onClick={() => onSeekTo(selectedNode.timestamp_ms!)}
                    className="inline-flex cursor-pointer items-center gap-1 rounded bg-cyan-500/15 px-2 py-0.5 font-mono text-[11px] text-cyan-300 hover:bg-cyan-500/25"
                  >
                    <Clock className="h-3 w-3" />
                    Seek {formatTimestampMs(selectedNode.timestamp_ms)}
                  </button>
                )}
              </div>
              {selectedNode.subtitle && (
                <p className="text-slate-300">{selectedNode.subtitle}</p>
              )}
              {typeof selectedNode.metadata?.description === 'string' && (
                <p className="leading-relaxed text-slate-400">
                  {selectedNode.metadata.description}
                </p>
              )}

              {/* Connected Edge List */}
              {selectedEdges.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-1.5">
                  {selectedEdges.map((edge) => (
                    <span
                      key={edge.id}
                      className="rounded border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-[10px] text-slate-300"
                    >
                      {edge.source} —{edge.relationship}→ {edge.target}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {selectedNode.evidence_url && (
              <img
                src={resolveApiUrl(selectedNode.evidence_url)}
                alt={selectedNode.label}
                onClick={() =>
                  onPreviewEvidence?.(
                    resolveApiUrl(selectedNode.evidence_url!),
                    `${selectedNode.label} — ${selectedNode.subtitle ?? ''}`
                  )
                }
                className="h-24 w-32 cursor-pointer rounded-lg border border-emerald-500/40 object-cover transition hover:opacity-90"
              />
            )}
          </div>
        </div>
      )}
    </div>
  );
}
