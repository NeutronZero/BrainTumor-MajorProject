import React from 'react';

interface SystemStateBadgeProps {
  state: string;
}

const STATE_CONFIG: Record<string, { color: string; bg: string; border: string; glyph: string; label: string }> = {
  healthy: {
    color: 'text-teal-300',
    bg: 'bg-teal-950/50',
    border: 'border-teal-500/40',
    glyph: '●',
    label: 'HEALTHY',
  },
  tumor_localized: {
    color: 'text-amber-300',
    bg: 'bg-amber-950/50',
    border: 'border-amber-500/40',
    glyph: '◆',
    label: 'TUMOR LOCALIZED',
  },
  tumor_unlocalized: {
    color: 'text-rose-400',
    bg: 'bg-rose-950/50',
    border: 'border-rose-500/40',
    glyph: '▲',
    label: 'TUMOR UNLOCALIZED',
  },
  uncertain: {
    color: 'text-purple-300',
    bg: 'bg-purple-950/50',
    border: 'border-purple-500/40',
    glyph: '◐',
    label: 'UNCERTAIN',
  },
  degraded: {
    color: 'text-red-400',
    bg: 'bg-red-950/50',
    border: 'border-red-500/40',
    glyph: '✕',
    label: 'DEGRADED',
  },
};

export const SystemStateBadge: React.FC<SystemStateBadgeProps> = ({ state }) => {
  const conf = STATE_CONFIG[state] || {
    color: 'text-slate-300',
    bg: 'bg-slate-900',
    border: 'border-slate-700',
    glyph: '●',
    label: state?.toUpperCase() || 'UNKNOWN',
  };

  return (
    <span
      className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full border text-xs font-bold tracking-wider uppercase transition-all shadow-sm ${conf.color} ${conf.bg} ${conf.border}`}
    >
      <span className="text-sm font-black">{conf.glyph}</span>
      <span>{conf.label}</span>
    </span>
  );
};
