import React from 'react';
import type { ExplainResponse } from '../types';
import { Eye, FileText, Crosshair, Sparkles } from 'lucide-react';

interface Props {
  explainData: ExplainResponse;
  originalImageUrl: string;
}

export const ExplainViewer: React.FC<Props> = ({ explainData, originalImageUrl }) => {
  const gradcamOverlay = explainData.gradcam?.overlay_png_b64
    ? `data:image/png;base64,${explainData.gradcam.overlay_png_b64}`
    : null;

  const segOverlay = explainData.segmentation_vis?.overlay_png_b64
    ? `data:image/png;base64,${explainData.segmentation_vis.overlay_png_b64}`
    : null;

  const camMassInBbox = explainData.segmentation_vis?.focus_in_bbox;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Panel 1: Original */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col">
          <div className="flex items-center gap-2 mb-3 text-slate-300 font-medium text-xs tracking-wider uppercase">
            <Eye className="w-4 h-4 text-cyan-400" />
            <span>Input MRI Slice</span>
          </div>
          <div className="aspect-square rounded-lg bg-black/60 overflow-hidden border border-slate-800 flex items-center justify-center">
            <img
              src={originalImageUrl}
              alt="Input Slice"
              className="w-full h-full object-contain"
            />
          </div>
          <span className="text-[11px] text-slate-400 mt-2 text-center">Unprocessed input MRI</span>
        </div>

        {/* Panel 2: Grad-CAM Overlay */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col">
          <div className="flex items-center gap-2 mb-3 text-slate-300 font-medium text-xs tracking-wider uppercase">
            <Sparkles className="w-4 h-4 text-amber-400" />
            <span>Grad-CAM ({explainData.gradcam?.target_layer || 'Target Layer'})</span>
          </div>
          <div className="aspect-square rounded-lg bg-black/60 overflow-hidden border border-slate-800 flex items-center justify-center">
            {gradcamOverlay ? (
              <img
                src={gradcamOverlay}
                alt="Grad-CAM Overlay"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-xs text-slate-400 text-center p-4">
                No Grad-CAM overlay generated
              </div>
            )}
          </div>
          <span className="text-[11px] text-slate-400 mt-2 text-center">
            Class activation map (descriptive observer)
          </span>
        </div>

        {/* Panel 3: Segmentation / Localization Overlay */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col">
          <div className="flex items-center gap-2 mb-3 text-slate-300 font-medium text-xs tracking-wider uppercase">
            <Crosshair className="w-4 h-4 text-emerald-400" />
            <span>Segmentation & Bounding Box</span>
          </div>
          <div className="aspect-square rounded-lg bg-black/60 overflow-hidden border border-slate-800 flex items-center justify-center">
            {segOverlay ? (
              <img
                src={segOverlay}
                alt="Segmentation Overlay"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-xs text-slate-400 text-center p-4">
                {explainData.segmentation_state === 'empty'
                  ? 'No localized tumor mask'
                  : 'Segmentation unavailable (system degraded)'}
              </div>
            )}
          </div>
          <div className="text-[11px] text-slate-400 mt-2 text-center">
            {camMassInBbox !== undefined && (
              <span className="font-mono text-cyan-300">
                CAM Mass inside BBox: {(camMassInBbox * 100).toFixed(1)}%
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Forensic / Explanation Audit Report */}
      {explainData.report_text && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-5">
          <div className="flex items-center gap-2 mb-3 text-slate-200 font-semibold text-sm">
            <FileText className="w-4 h-4 text-cyan-400" />
            <span>Clinical Explanatory Audit Log</span>
          </div>
          <pre className="font-mono text-xs text-slate-300 bg-black/40 p-4 rounded-lg overflow-x-auto whitespace-pre-wrap leading-relaxed border border-slate-800/80">
            {explainData.report_text}
          </pre>
        </div>
      )}
    </div>
  );
};
