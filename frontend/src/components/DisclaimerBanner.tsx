import React from 'react';
import { ShieldAlert } from 'lucide-react';
import { Badge } from './ui/Badge';

interface Props {
  text?: string;
}

const DEFAULT_DISCLAIMER =
  'Engineering prototype output — not a medical diagnosis. Not a certified medical device; never use for clinical diagnosis, triage, or therapy planning. Research use only (retrospective BRISC 2025 data).';

export const DisclaimerBanner: React.FC<Props> = ({ text = DEFAULT_DISCLAIMER }) => {
  return (
    <div className="rounded-xl border border-amber-500/25 bg-amber-950/15 px-4 py-3 text-xs text-amber-200/85 flex items-start gap-3">
      <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" strokeWidth={1.75} aria-hidden="true" />
      <div className="leading-relaxed">
        <Badge variant="amber" className="mr-2">Research Use Only</Badge>
        {text}
      </div>
    </div>
  );
};
