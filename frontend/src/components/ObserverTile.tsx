import React from 'react';
import { cn } from '../lib/utils';
import { Card } from './ui/Card';

interface ObserverTileProps {
  label: string;
  value: string;
  detail: string;
  status: 'good' | 'warning' | 'alert' | 'neutral';
}

const STATUS_MAP = {
  good: { dot: 'bg-mint', border: 'border-mint-dim/60' },
  warning: { dot: 'bg-amber-400', border: 'border-amber-500/25' },
  alert: { dot: 'bg-rose-400', border: 'border-rose-500/25' },
  neutral: { dot: 'bg-ink-muted', border: 'border-border-hairline' },
};

export const ObserverTile: React.FC<ObserverTileProps> = ({ label, value, detail, status }) => {
  const conf = STATUS_MAP[status] || STATUS_MAP.neutral;

  return (
    <Card className={cn('p-4 flex flex-col justify-between', conf.border)}>
      <div className="flex items-center gap-2">
        <span className={cn('w-1.5 h-1.5 rounded-full shrink-0', conf.dot)} aria-hidden="true" />
        <span className="text-[11px] font-semibold tracking-[0.06em] text-ink-muted uppercase">
          {label}
        </span>
      </div>
      <div className="mt-3">
        <div className="font-display text-lg font-bold text-ink-strong tracking-tight tabular-nums">
          {value}
        </div>
        <div className="text-xs text-ink-muted mt-1 leading-snug" title={detail}>
          {detail}
        </div>
      </div>
    </Card>
  );
};
