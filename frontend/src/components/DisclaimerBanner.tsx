import React from 'react';
import { ShieldAlert } from 'lucide-react';

interface Props {
  text?: string;
}

const DEFAULT_DISCLAIMER =
  'Engineering prototype output — not a medical diagnosis. Not a certified medical device; never use for clinical diagnosis, triage, or therapy planning. Research use only (retrospective BRISC 2025 data).';

export const DisclaimerBanner: React.FC<Props> = ({ text = DEFAULT_DISCLAIMER }) => {
  return (
    <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 px-4 py-3 text-xs text-amber-200/90 flex items-start gap-3 shadow-inner">
      <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
      <div className="leading-relaxed">
        <span className="font-semibold text-amber-300 mr-1.5 uppercase tracking-wider text-[10px] bg-amber-500/20 px-1.5 py-0.5 rounded">
          Research Use Only
        </span>
        {text}
      </div>
    </div>
  );
};
