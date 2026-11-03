import React from 'react';

interface ObserverTileProps {
  label: string;
  value: string;
  detail: string;
  status: 'good' | 'warning' | 'alert' | 'neutral';
}

const STATUS_MAP = {
  good: { dot: 'bg-emerald-400', border: 'border-emerald-500/20', text: 'text-emerald-400' },
  warning: { dot: 'bg-amber-400', border: 'border-amber-500/20', text: 'text-amber-400' },
  alert: { dot: 'bg-rose-400', border: 'border-rose-500/20', text: 'text-rose-400' },
  neutral: { dot: 'bg-slate-400', border: 'border-slate-700/50', text: 'text-slate-300' },
};

export const ObserverTile: React.FC<ObserverTileProps> = ({ label, value, detail, status }) => {
  const conf = STATUS_MAP[status] || STATUS_MAP.neutral;

  return (
    <div className={`p-4 rounded-xl bg-slate-900/80 border ${conf.border} backdrop-blur-sm shadow-md flex flex-col justify-between`}>
      <div className="flex items-center gap-2">
        <span className={`w-2 h-2 rounded-full ${conf.dot} animate-pulse`} />
        <span className="text-[11px] font-bold tracking-widest text-slate-400 uppercase">
          {label}
        </span>
      </div>
      <div className="mt-2.5">
        <div className="text-xl font-bold text-slate-100 tracking-tight">
          {value}
        </div>
        <div className="text-xs text-slate-400 mt-1 truncate" title={detail}>
          {detail}
        </div>
      </div>
    </div>
  );
};
