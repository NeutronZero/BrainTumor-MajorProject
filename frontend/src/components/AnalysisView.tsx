import React from 'react';
import type { AnalyzeResponse } from '../types';
import { SystemStateBadge } from './SystemStateBadge';
import { ObserverTile } from './ObserverTile';
import { Activity, AlertTriangle, Crosshair } from 'lucide-react';

interface Props {
  data: AnalyzeResponse;
  imageUrl: string;
}

const CLASS_COLORS: Record<string, { text: string; bg: string; fill: string }> = {
  glioma: { text: 'text-orange-400', bg: 'bg-orange-500/10', fill: 'bg-orange-500' },
  meningioma: { text: 'text-amber-400', bg: 'bg-amber-500/10', fill: 'bg-amber-500' },
  pituitary: { text: 'text-emerald-400', bg: 'bg-emerald-500/10', fill: 'bg-emerald-500' },
  notumor: { text: 'text-teal-400', bg: 'bg-teal-500/10', fill: 'bg-teal-500' },
};

export const AnalysisView: React.FC<Props> = ({ data, imageUrl }) => {
  const classConf = CLASS_COLORS[data.predicted_class] || {
    text: 'text-slate-300',
    bg: 'bg-slate-700/20',
    fill: 'bg-slate-500',
  };

  const probEntries = Object.entries(data.probabilities || {}).sort((a, b) => b[1] - a[1]);

  // Quality logic
  const qVerdict = data.quality?.verdict;
  const qFailed = data.quality?.failed || [];
  const qStatus = qVerdict === 'accept' ? 'good' : qVerdict === 'reject' ? 'alert' : 'warning';
  const qDetail = qFailed.length > 0 ? `Failed: ${qFailed.join(', ')}` : 'Q01–Q09 verification clear';

  // Consistency logic
  const con = data.consistency;
  const conFlagged = con?.flagged;
  const conStatus = conFlagged ? 'alert' : con ? 'good' : 'neutral';
  const conDetail = con ? `K=${con.k} · σ=${con.sigma}${conFlagged ? ' · FLAGGED' : ' · Stable'}` : 'Not computed';

  // Reliability logic
  const rel = data.reliability?.reliability;
  const relSummary = rel?.summary || 'N/A';
  const relStatus = relSummary === 'stable' ? 'good' : relSummary === 'uncertain' ? 'warning' : 'alert';
  const relDetail = rel?.clinical_meaning || 'Observers consistent with verdict';

  return (
    <div className="space-y-6">
      {/* Top Banner: System State */}
      <div className="flex flex-wrap items-center justify-between gap-4 p-4 rounded-xl bg-slate-900 border border-slate-800">
        <div className="flex items-center gap-3">
          <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold">
            Resolved System State:
          </span>
          <SystemStateBadge state={data.system_state} />
        </div>
        <div className="text-xs text-slate-400 font-mono">
          Protocol: BRISC-2025 · Dual-Stage Diagnostic
        </div>
      </div>

      {/* Primary Card: Image + Verdict & Class Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 p-6 rounded-2xl bg-slate-900/90 border border-slate-800 shadow-xl backdrop-blur-md">
        {/* Left: Input Image */}
        <div className="lg:col-span-5 flex flex-col items-center">
          <div className="w-full aspect-square rounded-xl bg-black/60 border border-slate-800/80 overflow-hidden flex items-center justify-center relative group">
            <img
              src={imageUrl}
              alt="Scan"
              className="w-full h-full object-contain"
            />
            <div className="absolute top-2 left-2 px-2 py-1 bg-black/70 backdrop-blur rounded text-[10px] font-mono text-slate-300 border border-white/10">
              Input MRI
            </div>
          </div>
          <p className="text-[11px] text-slate-400 mt-2 text-center">
            Retrospective axial T1 / FLAIR scan
          </p>
        </div>

        {/* Right: Model Inferences & Probabilities */}
        <div className="lg:col-span-7 flex flex-col justify-between space-y-6">
          <div>
            <span className="text-[11px] font-bold uppercase tracking-widest text-slate-400">
              Diagnostic Classification
            </span>
            <div className="mt-1 flex items-baseline gap-3">
              <h2 className={`text-3xl font-extrabold capitalize tracking-tight ${classConf.text}`}>
                {data.predicted_class}
              </h2>
              <span className="text-xs font-semibold px-2.5 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-slate-300">
                {data.classification_state}
              </span>
            </div>

            {/* Calibrated Confidence Bar */}
            <div className="mt-5 space-y-2">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-slate-400">Calibrated Model Confidence</span>
                <span className="font-mono text-cyan-400 font-bold">
                  {(data.confidence * 100).toFixed(2)}%
                </span>
              </div>
              <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-teal-500 to-cyan-400 rounded-full transition-all duration-700"
                  style={{ width: `${Math.min(Math.max(data.confidence * 100, 0), 100)}%` }}
                />
              </div>
            </div>

            {/* Probabilities table */}
            <div className="mt-6 space-y-2.5">
              <span className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
                Posterior Probabilities
              </span>
              <div className="space-y-2">
                {probEntries.map(([cls, prob]) => {
                  const cColor = CLASS_COLORS[cls] || { text: 'text-slate-300', fill: 'bg-slate-500' };
                  const pct = prob * 100;
                  return (
                    <div key={cls} className="flex items-center gap-3 text-xs">
                      <span className="w-24 capitalize text-slate-300 font-medium">{cls}</span>
                      <div className="flex-1 h-2 rounded bg-slate-800/80 overflow-hidden">
                        <div
                          className={`h-full ${cColor.fill} rounded transition-all duration-500`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="w-14 text-right font-mono text-slate-200">
                        {prob.toFixed(4)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Localization Details */}
          <div className="p-3.5 rounded-xl bg-slate-950/60 border border-slate-800/80 text-xs">
            <div className="flex items-center gap-2 text-slate-300 font-semibold mb-1.5">
              <Crosshair className="w-3.5 h-3.5 text-cyan-400" />
              <span>Tumor Segmentation Localization</span>
              <span className="ml-auto text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 uppercase">
                {data.segmentation_state}
              </span>
            </div>
            {data.segmentation_state === 'nonempty' && data.localization ? (
              <div className="grid grid-cols-3 gap-2 mt-2 text-slate-400 font-mono text-[11px]">
                <div>
                  <span className="block text-slate-400 text-[9px] uppercase">Area</span>
                  <span className="text-slate-200 font-semibold">{data.localization.area_pixels} px</span>
                </div>
                <div>
                  <span className="block text-slate-400 text-[9px] uppercase">Bounding Box</span>
                  <span className="text-slate-200 font-semibold">[{data.localization.bbox?.join(', ')}]</span>
                </div>
                <div>
                  <span className="block text-slate-400 text-[9px] uppercase">Centroid</span>
                  <span className="text-slate-200 font-semibold">
                    {data.localization.centroid ? `(${data.localization.centroid[0].toFixed(1)}, ${data.localization.centroid[1].toFixed(1)})` : 'N/A'}
                  </span>
                </div>
              </div>
            ) : (
              <p className="text-slate-400 text-xs italic">
                {data.segmentation_state === 'empty'
                  ? 'No tumor area detected in slice.'
                  : 'Segmentation unavailable (running in degraded fallback mode).'}
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Engineering Observers: 3 Metric Cards */}
      <div>
        <div className="flex items-center gap-2 mb-3">
          <Activity className="w-4 h-4 text-cyan-400" />
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
            Engineering Observers (Audit & Quality Assurance)
          </h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <ObserverTile
            label="Input Quality"
            value={(qVerdict || 'N/A').toUpperCase()}
            detail={qDetail}
            status={qStatus}
          />
          <ObserverTile
            label="Consistency (Perturbation)"
            value={con ? `${(con.agreement_fraction * 100).toFixed(0)}% Agreement` : 'N/A'}
            detail={conDetail}
            status={conStatus}
          />
          <ObserverTile
            label="Reliability Synthesis"
            value={String(relSummary).toUpperCase()}
            detail={relDetail}
            status={relStatus}
          />
        </div>
      </div>

      {/* Warnings & Notices */}
      {data.warnings && data.warnings.length > 0 && (
        <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/30 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <span className="text-xs font-bold uppercase text-amber-300 tracking-wider">
              System Warnings
            </span>
            <ul className="text-xs text-amber-200/90 list-disc list-inside">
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
