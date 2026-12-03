import React from 'react';
import type { AnalyzeResponse } from '../types';
import { cn } from '../lib/utils';
import { Card } from './ui/Card';
import { Badge } from './ui/Badge';
import { SystemStateBadge } from './SystemStateBadge';
import { ObserverTile } from './ObserverTile';
import { Activity, AlertTriangle, Crosshair } from 'lucide-react';

interface Props {
  data: AnalyzeResponse;
  imageUrl: string;
}

const CLASS_COLORS: Record<string, { text: string; fill: string }> = {
  glioma: { text: 'text-orange-300', fill: 'bg-orange-400' },
  meningioma: { text: 'text-amber-300', fill: 'bg-amber-400' },
  pituitary: { text: 'text-mint', fill: 'bg-mint' },
  notumor: { text: 'text-emerald-300', fill: 'bg-emerald-400' },
};

export const AnalysisView: React.FC<Props> = ({ data, imageUrl }) => {
  const classConf = CLASS_COLORS[data.predicted_class] || {
    text: 'text-ink-secondary',
    fill: 'bg-ink-muted',
  };

  const probEntries = Object.entries(data.probabilities || {}).sort((a, b) => b[1] - a[1]);

  const qVerdict = data.quality?.verdict;
  const qFailed = data.quality?.failed || [];
  const qStatus = qVerdict === 'accept' ? 'good' : qVerdict === 'reject' ? 'alert' : 'warning';
  const qDetail = qFailed.length > 0 ? `Failed: ${qFailed.join(', ')}` : 'Q01–Q09 verification clear';

  const con = data.consistency;
  const conFlagged = con?.flagged;
  const conStatus = conFlagged ? 'alert' : con ? 'good' : 'neutral';
  const conDetail = con
    ? `K=${con.k} · σ=${con.sigma}${conFlagged ? ' · FLAGGED' : ' · Stable'}`
    : 'Not computed';

  const rel = data.reliability?.reliability;
  const relSummary = rel?.summary || 'N/A';
  const relStatus = relSummary === 'stable' ? 'good' : relSummary === 'uncertain' ? 'warning' : 'alert';
  const relDetail = rel?.clinical_meaning || 'Observers consistent with verdict';

  return (
    <div className="space-y-5">
      {/* Top Banner: System State */}
      <Card className="animate-enter flex flex-wrap items-center justify-between gap-4 px-4 py-3.5">
        <div className="flex items-center gap-3">
          <span className="text-[11px] uppercase tracking-[0.08em] text-ink-muted font-semibold">
            Resolved system state
          </span>
          <SystemStateBadge state={data.system_state} />
        </div>
        <div className="text-[11px] text-ink-muted font-mono">
          Protocol: BRISC-2025 · Dual-Stage Pipeline
        </div>
      </Card>

      {/* Primary Card: Image + Verdict & Class Breakdown */}
      <Card className="animate-enter-delay-1 rounded-2xl grid grid-cols-1 lg:grid-cols-12 gap-6 p-5 sm:p-6">
        {/* Left: Input Image */}
        <div className="lg:col-span-5 flex flex-col">
          <div className="w-full aspect-square rounded-xl bg-surface-inset border border-border-hairline overflow-hidden flex items-center justify-center relative">
            <img
              src={imageUrl}
              alt="Input MRI slice"
              className="w-full h-full object-contain"
            />
            <div className="absolute top-2.5 left-2.5 px-2 py-0.5 bg-canvas/85 backdrop-blur rounded text-[10px] font-mono text-ink-secondary border border-border-subtle">
              Input MRI
            </div>
          </div>
          <p className="text-[11px] text-ink-muted mt-2.5 text-center font-mono">
            Retrospective axial T1 / FLAIR slice
          </p>
        </div>

        {/* Right: Model Inferences & Probabilities */}
        <div className="lg:col-span-7 flex flex-col justify-between space-y-6">
          <div>
            <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-ink-muted">
              Diagnostic classification
            </span>
            <div className="mt-1.5 flex items-baseline gap-3 flex-wrap">
              <h2 className={cn('font-display text-3xl font-bold capitalize tracking-[-0.02em]', classConf.text)}>
                {data.predicted_class}
              </h2>
              <Badge>{data.classification_state}</Badge>
            </div>

            {/* Calibrated Confidence Bar */}
            <div className="mt-5 space-y-2">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-ink-muted">Calibrated model confidence</span>
                <span className="font-mono text-mint font-medium tabular-nums">
                  {(data.confidence * 100).toFixed(2)}%
                </span>
              </div>
              <div className="w-full h-2 rounded-full bg-surface-elevated overflow-hidden">
                <div
                  className="h-full bg-mint rounded-full transition-all duration-500"
                  style={{ width: `${Math.min(Math.max(data.confidence * 100, 0), 100)}%` }}
                />
              </div>
            </div>

            {/* Probabilities table */}
            <div className="mt-6 space-y-2.5">
              <span className="text-[11px] font-semibold tracking-[0.08em] text-ink-muted uppercase">
                Posterior probabilities
              </span>
              <div className="space-y-2.5">
                {probEntries.map(([cls, prob]) => {
                  const cColor = CLASS_COLORS[cls] || { text: 'text-ink-secondary', fill: 'bg-ink-muted' };
                  const pct = prob * 100;
                  return (
                    <div key={cls} className="flex items-center gap-3 text-xs">
                      <span className="w-24 capitalize text-ink font-medium">{cls}</span>
                      <div className="flex-1 h-1.5 rounded-full bg-surface-elevated overflow-hidden">
                        <div
                          className={cn('h-full rounded-full transition-all duration-500', cColor.fill)}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="w-14 text-right font-mono text-ink tabular-nums">
                        {prob.toFixed(4)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Localization Details */}
          <div className="p-4 rounded-xl bg-surface-elevated/70 border border-border-hairline text-xs">
            <div className="flex items-center gap-2 text-ink font-semibold mb-2">
              <Crosshair className="w-3.5 h-3.5 text-mint" strokeWidth={1.75} aria-hidden="true" />
              <span>Tumor segmentation localization</span>
              <Badge className="ml-auto">{data.segmentation_state}</Badge>
            </div>
            {data.segmentation_state === 'nonempty' && data.localization ? (
              <div className="grid grid-cols-3 gap-3 mt-2.5 text-ink-muted font-mono text-[11px] tabular-nums">
                <div>
                  <span className="block text-[9px] uppercase tracking-wider">Area</span>
                  <span className="text-ink font-medium">{data.localization.area_pixels} px</span>
                </div>
                <div>
                  <span className="block text-[9px] uppercase tracking-wider">Bounding Box</span>
                  <span className="text-ink font-medium">[{data.localization.bbox?.join(', ')}]</span>
                </div>
                <div>
                  <span className="block text-[9px] uppercase tracking-wider">Centroid</span>
                  <span className="text-ink font-medium">
                    {data.localization.centroid
                      ? `(${data.localization.centroid[0].toFixed(1)}, ${data.localization.centroid[1].toFixed(1)})`
                      : 'N/A'}
                  </span>
                </div>
              </div>
            ) : (
              <p className="text-ink-muted text-xs">
                {data.segmentation_state === 'empty'
                  ? 'No tumor area detected in slice.'
                  : 'Segmentation unavailable (running in degraded fallback mode).'}
              </p>
            )}
          </div>
        </div>
      </Card>

      {/* Engineering Observers: 3 Metric Cards */}
      <div className="animate-enter-delay-2">
        <div className="flex items-center gap-2 mb-3">
          <Activity className="w-3.5 h-3.5 text-mint" strokeWidth={1.75} aria-hidden="true" />
          <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-ink-muted">
            Engineering observers · quality & reliability
          </h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <ObserverTile
            label="Input quality"
            value={(qVerdict || 'N/A').toUpperCase()}
            detail={qDetail}
            status={qStatus}
          />
          <ObserverTile
            label="Consistency (perturbation)"
            value={con ? `${(con.agreement_fraction * 100).toFixed(0)}% Agreement` : 'N/A'}
            detail={conDetail}
            status={conStatus}
          />
          <ObserverTile
            label="Reliability synthesis"
            value={String(relSummary).toUpperCase()}
            detail={relDetail}
            status={relStatus}
          />
        </div>
      </div>

      {/* Warnings & Notices */}
      {data.warnings && data.warnings.length > 0 && (
        <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/30 flex items-start gap-3">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" strokeWidth={1.75} aria-hidden="true" />
          <div className="space-y-1">
            <span className="text-[11px] font-semibold uppercase text-amber-300 tracking-[0.06em]">
              System warnings
            </span>
            <ul className="text-xs text-amber-200/90 list-disc list-inside space-y-0.5">
              {data.warnings.map((w, idx) => (
                <li key={idx}>{w}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
};
