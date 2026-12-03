import React from 'react';
import { cn } from '../lib/utils';

interface SystemStateBadgeProps {
  state: string;
}

const STATE_CONFIG: Record<string, { color: string; bg: string; border: string; glyph: string; label: string }> = {
  healthy: {
    color: 'text-mint',
    bg: 'bg-mint-surface',
    border: 'border-mint-dim',
    glyph: '●',
    label: 'HEALTHY',
  },
  tumor_localized: {
    color: 'text-amber-300',
    bg: 'bg-amber-950/35',
    border: 'border-amber-500/35',
    glyph: '◆',
    label: 'TUMOR LOCALIZED',
  },
  tumor_unlocalized: {
    color: 'text-rose-300',
    bg: 'bg-rose-950/35',
    border: 'border-rose-500/35',
    glyph: '▲',
    label: 'TUMOR UNLOCALIZED',
  },
  uncertain: {
    color: 'text-amber-200',
    bg: 'bg-amber-950/25',
    border: 'border-amber-500/30',
    glyph: '◐',
    label: 'UNCERTAIN',
  },
  degraded: {
    color: 'text-rose-300',
    bg: 'bg-rose-950/40',
    border: 'border-rose-500/40',
    glyph: '✕',
    label: 'DEGRADED',
  },
};

export const SystemStateBadge: React.FC<SystemStateBadgeProps> = ({ state }) => {
  const conf = STATE_CONFIG[state] || {
    color: 'text-ink-secondary',
    bg: 'bg-surface-elevated',
    border: 'border-border-subtle',
    glyph: '●',
    label: state?.toUpperCase() || 'UNKNOWN',
  };

  return (
    <span
      className={cn(
        'inline-flex items-center gap-2 px-3 py-1 rounded-md border text-[11px] font-mono font-medium tracking-[0.05em] uppercase',
        conf.color,
        conf.bg,
        conf.border
      )}
    >
      <span className="text-xs leading-none" aria-hidden="true">{conf.glyph}</span>
      <span>{conf.label}</span>
    </span>
  );
};
