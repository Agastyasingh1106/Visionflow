import { AlertCircle, CheckCircle2, Clock, Loader2 } from 'lucide-react';
import type { VideoStatus } from '../types';

interface StatusBadgeProps {
  status: VideoStatus;
  className?: string;
}

const STATUS_STYLES: Record<
  VideoStatus,
  { label: string; classes: string; dot?: string }
> = {
  uploaded: {
    label: 'Uploaded',
    classes: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  },
  processing: {
    label: 'Processing',
    classes: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  },
  completed: {
    label: 'Completed',
    classes: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  },
  failed: {
    label: 'Failed',
    classes: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  },
};

export function StatusBadge({ status, className = '' }: StatusBadgeProps) {
  const cfg = STATUS_STYLES[status];

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium tracking-wide ${cfg.classes} ${className}`}
    >
      {status === 'uploaded' && <Clock className="h-3.5 w-3.5" />}
      {status === 'processing' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
      {status === 'completed' && <CheckCircle2 className="h-3.5 w-3.5" />}
      {status === 'failed' && <AlertCircle className="h-3.5 w-3.5" />}
      {cfg.label}
    </span>
  );
}
