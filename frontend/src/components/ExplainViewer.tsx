import React, { useState } from 'react';
import type { ExplainResponse } from '../types';
import { Card } from './ui/Card';
import { Button } from './ui/Button';
import { Eye, FileText, Crosshair, Sparkles, Copy, Check } from 'lucide-react';

interface Props {
  explainData: ExplainResponse;
  originalImageUrl: string;
}

export const ExplainViewer: React.FC<Props> = ({ explainData, originalImageUrl }) => {
  const [copied, setCopied] = useState(false);

  const gradcamOverlay = explainData.gradcam?.overlay_png_b64
    ? `data:image/png;base64,${explainData.gradcam.overlay_png_b64}`
    : null;

  const segOverlay = explainData.segmentation_vis?.overlay_png_b64
    ? `data:image/png;base64,${explainData.segmentation_vis.overlay_png_b64}`
    : null;

  const camMassInBbox = explainData.segmentation_vis?.focus_in_bbox;

  const handleCopyReport = async () => {
    if (!explainData.report_text) return;
    try {
      await navigator.clipboard.writeText(explainData.report_text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API may be unavailable in restricted contexts
    }
  };

  return (
    <div className="space-y-5">
      <div className="animate-enter grid grid-cols-1 md:grid-cols-3 gap-5">
        {/* Panel 1: Original */}
        <Card className="p-4 flex flex-col">
          <div className="flex items-center gap-2 mb-3 text-ink font-medium text-xs tracking-[0.04em] uppercase">
            <Eye className="w-3.5 h-3.5 text-mint" strokeWidth={1.75} aria-hidden="true" />
            <span>Input MRI slice</span>
          </div>
          <div className="aspect-square rounded-lg bg-surface-inset overflow-hidden border border-border-hairline flex items-center justify-center">
            <img
              src={originalImageUrl}
              alt="Input Slice"
              className="w-full h-full object-contain"
            />
          </div>
          <span className="text-[11px] text-ink-muted mt-2.5 text-center">Unprocessed input MRI</span>
        </Card>

        {/* Panel 2: Grad-CAM Overlay */}
        <Card className="p-4 flex flex-col">
          <div className="flex items-center gap-2 mb-3 text-ink font-medium text-xs tracking-[0.04em] uppercase">
            <Sparkles className="w-3.5 h-3.5 text-amber-400" strokeWidth={1.75} aria-hidden="true" />
            <span className="truncate">Grad-CAM ({explainData.gradcam?.target_layer || 'Target Layer'})</span>
          </div>
          <div className="aspect-square rounded-lg bg-surface-inset overflow-hidden border border-border-hairline flex items-center justify-center">
            {gradcamOverlay ? (
              <img
                src={gradcamOverlay}
                alt="Grad-CAM Overlay"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-xs text-ink-muted text-center p-4">
                No Grad-CAM overlay generated
              </div>
            )}
          </div>
          <span className="text-[11px] text-ink-muted mt-2.5 text-center">
            Class activation map (descriptive observer)
          </span>
        </Card>

        {/* Panel 3: Segmentation / Localization Overlay */}
        <Card className="p-4 flex flex-col">
          <div className="flex items-center gap-2 mb-3 text-ink font-medium text-xs tracking-[0.04em] uppercase">
            <Crosshair className="w-3.5 h-3.5 text-mint" strokeWidth={1.75} aria-hidden="true" />
            <span>Segmentation & bbox</span>
          </div>
          <div className="aspect-square rounded-lg bg-surface-inset overflow-hidden border border-border-hairline flex items-center justify-center">
            {segOverlay ? (
              <img
                src={segOverlay}
                alt="Segmentation Overlay"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-xs text-ink-muted text-center p-4">
                {explainData.segmentation_state === 'empty'
                  ? 'No localized tumor mask'
                  : 'Segmentation unavailable (system degraded)'}
              </div>
            )}
          </div>
          <div className="text-[11px] text-ink-muted mt-2.5 text-center min-h-[16px]">
            {camMassInBbox !== undefined ? (
              <span className="font-mono text-mint tabular-nums">
                CAM mass in BBox: {(camMassInBbox * 100).toFixed(1)}%
              </span>
            ) : (
              <span>Tumor boundary overlay</span>
            )}
          </div>
        </Card>
      </div>

      {/* Forensic / Explanation Audit Report */}
      {explainData.report_text && (
        <Card className="animate-enter-delay-1 p-5">
          <div className="flex items-center justify-between gap-3 mb-3">
            <div className="flex items-center gap-2 text-ink font-semibold text-xs uppercase tracking-[0.06em]">
              <FileText className="w-3.5 h-3.5 text-mint" strokeWidth={1.75} aria-hidden="true" />
              <span>Explanatory audit log</span>
            </div>
            <Button
              variant="secondary"
              size="sm"
              onClick={handleCopyReport}
              className="min-h-[30px] px-2.5 py-1 text-[11px] font-mono rounded-md"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-mint" strokeWidth={2} />
                  <span className="text-mint">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" strokeWidth={1.75} />
                  <span>Copy log</span>
                </>
              )}
            </Button>
          </div>
          <pre className="font-mono text-xs text-ink-secondary bg-surface-inset p-4 rounded-lg overflow-x-auto whitespace-pre-wrap leading-relaxed border border-border-hairline">
            {explainData.report_text}
          </pre>
        </Card>
      )}
    </div>
  );
};
