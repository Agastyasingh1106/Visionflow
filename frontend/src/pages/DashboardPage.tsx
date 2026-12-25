import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  CheckCircle2,
  Film,
  Layers,
  RefreshCw,
  Trash2,
  UploadCloud,
  Video as VideoIcon,
} from 'lucide-react';
import {
  deleteVideo,
  fetchVideos,
  getVideoThumbnailUrl,
  uploadVideo,
} from '../api';
import { StatusBadge } from '../components/StatusBadge';
import type { VideoItem } from '../types';
import { formatDateTime, formatDuration } from '../utils';

export function DashboardPage() {
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadVideos = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const data = await fetchVideos();
      setVideos(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load videos.');
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadVideos();
  }, [loadVideos]);

  // Poll automatically whenever any video is uploaded or processing
  const hasActiveJobs = useMemo(
    () => videos.some((v) => v.status === 'uploaded' || v.status === 'processing'),
    [videos]
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const interval = window.setInterval(() => {
      void loadVideos(true);
    }, 2500);
    return () => window.clearInterval(interval);
  }, [hasActiveJobs, loadVideos]);

  const handleFile = useCallback(async (file: File | undefined) => {
    if (!file) return;
    setUploadError(null);

    if (!file.name.toLowerCase().endsWith('.mp4')) {
      setUploadError('Please select a valid .mp4 video file.');
      return;
    }

    setIsUploading(true);
    setUploadProgress(0);
    try {
      const created = await uploadVideo(file, (pct) => setUploadProgress(pct));
      setVideos((prev) => [created, ...prev.filter((v) => v.id !== created.id)]);
      if (fileInputRef.current) fileInputRef.current.value = '';
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setIsUploading(false);
      setUploadProgress(0);
    }
  }, []);

  const stats = useMemo(() => {
    const completed = videos.filter((v) => v.status === 'completed').length;
    const active = videos.filter(
      (v) => v.status === 'uploaded' || v.status === 'processing'
    ).length;
    const totalDetections = videos.reduce((acc, v) => acc + v.total_detections, 0);
    return { total: videos.length, completed, active, totalDetections };
  }, [videos]);

  async function handleDeleted(videoId: string) {
    setVideos((prev) => prev.filter((v) => v.id !== videoId));
  }

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      {/* Header & Stats */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
            Video Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload MP4 footage to extract metadata, run YOLO retail object detection, and inspect live canvas overlays.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadVideos()}
          className="inline-flex cursor-pointer items-center gap-2 self-start rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-sm font-medium text-slate-200 transition hover:border-slate-500 hover:bg-slate-800 sm:self-auto"
        >
          <RefreshCw className={`h-4 w-4 ${hasActiveJobs ? 'animate-spin text-amber-400' : ''}`} />
          {hasActiveJobs ? 'Polling Active Jobs...' : 'Refresh'}
        </button>
      </div>

      {/* Summary Metrics */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard icon={<Film className="h-5 w-5 text-cyan-400" />} label="Total Videos" value={stats.total} />
        <MetricCard icon={<CheckCircle2 className="h-5 w-5 text-emerald-400" />} label="Completed" value={stats.completed} />
        <MetricCard icon={<Activity className="h-5 w-5 text-amber-400" />} label="In Queue / Processing" value={stats.active} />
        <MetricCard icon={<Layers className="h-5 w-5 text-violet-400" />} label="Total Detections" value={stats.totalDetections.toLocaleString()} />
      </div>

      {/* Drag & Drop Upload Zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!isUploading) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (isUploading) return;
          const file = e.dataTransfer.files?.[0];
          void handleFile(file);
        }}
        onClick={() => {
          if (!isUploading) fileInputRef.current?.click();
        }}
        className={`relative cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition ${
          isDragging
            ? 'border-cyan-400 bg-cyan-500/10'
            : 'border-slate-700 bg-slate-900/60 hover:border-slate-500 hover:bg-slate-900'
        } ${isUploading ? 'pointer-events-none opacity-80' : ''}`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".mp4,video/mp4"
          className="hidden"
          onChange={(e) => void handleFile(e.target.files?.[0])}
        />

        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-cyan-500/10 text-cyan-400 ring-1 ring-cyan-500/20">
          <UploadCloud className="h-6 w-6" />
        </div>
        <h2 className="mt-4 text-base font-medium text-white">
          {isUploading ? `Uploading video… ${uploadProgress}%` : 'Drop an MP4 video here, or click to browse'}
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Raw MP4 is preserved for zero-copy streaming. Detections are stored in PostgreSQL and overlaid live via HTML5 Canvas.
        </p>

        {isUploading && (
          <div className="mx-auto mt-4 h-2 w-full max-w-md overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-cyan-400 transition-all duration-150"
              style={{ width: `${uploadProgress}%` }}
            />
          </div>
        )}

        {uploadError && (
          <p className="mt-3 text-sm font-medium text-rose-400">{uploadError}</p>
        )}
      </div>

      {/* Video Grid */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-medium text-white">Uploaded Videos</h2>
          <span className="text-xs text-slate-400">
            {videos.length} {videos.length === 1 ? 'video' : 'videos'}
          </span>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}

        {loading ? (
          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {[0, 1, 2].map((key) => (
              <div
                key={key}
                className="h-72 animate-pulse rounded-2xl border border-slate-800 bg-slate-900/50"
              />
            ))}
          </div>
        ) : videos.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/40 px-6 py-16 text-center">
            <VideoIcon className="h-10 w-10 text-slate-600" />
            <p className="mt-3 text-sm font-medium text-slate-300">No videos uploaded yet</p>
            <p className="mt-1 text-xs text-slate-500">
              Upload your first MP4 file above to begin detection analysis.
            </p>
          </div>
        ) : (
          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {videos.map((video) => (
              <VideoCard key={video.id} video={video} onDeleted={handleDeleted} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function MetricCard({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: string | number;
}) {
  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/70 p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        {icon}
      </div>
      <div className="mt-2 text-2xl font-semibold tracking-tight text-white">
        {value}
      </div>
    </div>
  );
}

function VideoCard({ video, onDeleted }: { video: VideoItem; onDeleted: (id: string) => void }) {
  const [thumbFailed, setThumbFailed] = useState(false);
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const handleDeleteClick = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDeleteError(null);
    setDeleteConfirmOpen(true);
  };

  const handleDeleteConfirm = async (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDeleting(true);
    setDeleteError(null);
    try {
      await deleteVideo(video.id);
      setDeleteConfirmOpen(false);
      onDeleted(video.id);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : 'Failed to delete video.');
    } finally {
      setDeleting(false);
    }
  };

  return (
    <>
      <div className="group relative flex flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/70 transition hover:border-cyan-500/50 hover:bg-slate-900">
        {/* Thumbnail */}
        <div className="relative aspect-video w-full overflow-hidden bg-slate-950">
          {video.thumbnail_path && !thumbFailed ? (
            <img
              src={getVideoThumbnailUrl(video.id)}
              alt={video.filename}
              onError={() => setThumbFailed(true)}
              className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
            />
          ) : (
            <div className="flex h-full w-full flex-col items-center justify-center text-slate-600">
              <VideoIcon className="h-10 w-10" />
              <span className="mt-2 text-xs">
                {video.status === 'processing' ? 'Extracting frame…' : 'No thumbnail'}
              </span>
            </div>
          )}

          {/* Overlay Badges */}
          <div className="absolute top-2.5 left-2.5">
            <StatusBadge status={video.status} className="backdrop-blur-md" />
          </div>
          {video.duration_sec != null && (
            <span className="absolute right-2.5 bottom-2.5 rounded-md bg-black/75 px-2 py-0.5 font-mono text-xs font-medium text-white backdrop-blur-sm">
              {formatDuration(video.duration_sec)}
            </span>
          )}

          {/* Delete button */}
          <button
            type="button"
            onClick={handleDeleteClick}
            disabled={deleting}
            title="Delete video"
            aria-label="Delete video"
            className="absolute top-2.5 right-2.5 z-10 inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-700 bg-black/60 p-2 text-slate-300 backdrop-blur-sm transition hover:border-rose-500/50 hover:bg-rose-500/30 hover:text-white disabled:opacity-50"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </div>

        {/* Metadata */}
        <div className="flex flex-1 flex-col justify-between p-4">
          <div>
            <Link
              to={`/videos/${video.id}`}
              className="focus:outline-none"
            >
              <h3
                className="truncate text-sm font-semibold text-white transition group-hover:text-cyan-300"
                title={video.filename}
              >
                {video.filename}
              </h3>
              <p className="mt-1 text-xs text-slate-400">
                {formatDateTime(video.uploaded_at)}
                {video.width && video.height ? ` · ${video.width}×${video.height}` : ''}
                {video.fps ? ` · ${video.fps.toFixed(1)} fps` : ''}
              </p>
            </Link>

            {video.status === 'failed' && video.error_message && (
              <p className="mt-2 line-clamp-2 rounded-lg bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-300">
                {video.error_message}
              </p>
            )}
          </div>

          <div className="mt-4 flex items-center justify-between border-t border-slate-800/80 pt-3 text-xs">
            <Link
              to={`/videos/${video.id}`}
              className="text-slate-400 hover:text-cyan-300"
            >
              Detections
            </Link>
            <Link
              to={`/videos/${video.id}`}
              className="font-mono font-semibold text-cyan-300 hover:text-cyan-200"
            >
              {video.total_detections.toLocaleString()}
            </Link>
          </div>
        </div>
      </div>

      {/* Delete confirmation modal */}
      {deleteConfirmOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setDeleteConfirmOpen(false);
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
                  This will permanently remove '{video.filename}' and all associated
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
                disabled={deleting}
                className="cursor-pointer rounded-lg border border-slate-700 px-3.5 py-2 text-sm font-medium text-slate-300 transition hover:bg-slate-800 disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleDeleteConfirm}
                disabled={deleting}
                className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-rose-600 px-3.5 py-2 text-sm font-medium text-white transition hover:bg-rose-700 disabled:opacity-50"
              >
                {deleting ? 'Deleting...' : 'Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
