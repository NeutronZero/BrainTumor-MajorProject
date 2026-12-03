import React, { useState, useEffect, useRef } from 'react';
import {
  Brain,
  Upload,
  Play,
  Sparkles,
  RefreshCw,
  Server,
  FileCheck2,
  FileImage,
  ExternalLink,
  ShieldCheck,
  AlertCircle,
  X,
  ArrowRight,
} from 'lucide-react';
import type { AnalyzeResponse, ExplainResponse, HealthResponse } from './types';
import { checkHealth, analyzeImage, explainImage } from './api';
import { cn } from './lib/utils';
import { Button } from './components/ui/Button';
import { Badge } from './components/ui/Badge';
import { Card } from './components/ui/Card';
import { AnalysisView } from './components/AnalysisView';
import { ExplainViewer } from './components/ExplainViewer';
import { DisclaimerBanner } from './components/DisclaimerBanner';

const PRESET_SAMPLES = [
  { name: 'Glioma (T1)', path: '/samples/sample_glioma.jpg', label: 'Glioma', modality: 'Axial T1' },
  { name: 'Meningioma (T1)', path: '/samples/sample_meningioma.jpg', label: 'Meningioma', modality: 'Axial T1' },
  { name: 'Pituitary (T1)', path: '/samples/sample_pituitary.jpg', label: 'Pituitary', modality: 'Axial T1' },
  { name: 'No Tumor (Control)', path: '/samples/sample_notumor.jpg', label: 'No Tumor', modality: 'Control T1' },
];

const AnalysisSkeleton: React.FC = () => (
  <div className="space-y-5 animate-pulse" aria-busy="true" aria-label="Running analysis">
    <div className="h-14 rounded-xl bg-surface border border-border-hairline" />
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 p-6 rounded-2xl bg-surface border border-border-hairline">
      <div className="lg:col-span-5 aspect-square rounded-xl bg-surface-elevated" />
      <div className="lg:col-span-7 flex flex-col justify-between space-y-6 py-2">
        <div className="space-y-3">
          <div className="h-3 w-36 rounded bg-surface-elevated" />
          <div className="h-9 w-52 rounded bg-surface-elevated" />
          <div className="h-2.5 w-full rounded bg-surface-elevated mt-6" />
          <div className="space-y-2.5 pt-4">
            <div className="h-3 w-full rounded bg-surface-elevated" />
            <div className="h-3 w-5/6 rounded bg-surface-elevated" />
            <div className="h-3 w-4/6 rounded bg-surface-elevated" />
            <div className="h-3 w-3/6 rounded bg-surface-elevated" />
          </div>
        </div>
        <div className="h-20 rounded-xl bg-surface-elevated" />
      </div>
    </div>
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
      <div className="h-28 rounded-xl bg-surface border border-border-hairline" />
      <div className="h-28 rounded-xl bg-surface border border-border-hairline" />
      <div className="h-28 rounded-xl bg-surface border border-border-hairline" />
    </div>
  </div>
);

const ExplainSkeleton: React.FC = () => (
  <div className="space-y-6 animate-pulse" aria-busy="true" aria-label="Generating visual explanations">
    <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
      <div className="aspect-square rounded-xl bg-surface border border-border-hairline" />
      <div className="aspect-square rounded-xl bg-surface border border-border-hairline" />
      <div className="aspect-square rounded-xl bg-surface border border-border-hairline" />
    </div>
    <div className="h-44 rounded-xl bg-surface border border-border-hairline" />
  </div>
);

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'analyze' | 'explain'>('analyze');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const previewRef = useRef<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | Blob | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>('');
  const [activeSampleName, setActiveSampleName] = useState<string | null>(null);

  const [includeExplain, setIncludeExplain] = useState<boolean>(true);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);
  const [explainResult, setExplainResult] = useState<ExplainResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const loadHealth = async () => {
    try {
      const data = await checkHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err: any) {
      setHealthError(err.message || 'Cannot reach FastAPI backend');
    }
  };

  useEffect(() => {
    let active = true;
    const fetchInitialHealth = async () => {
      try {
        const data = await checkHealth();
        if (active) {
          setHealth(data);
          setHealthError(null);
        }
      } catch (err: any) {
        if (active) {
          setHealthError(err.message || 'Cannot reach FastAPI backend');
        }
      }
    };
    void fetchInitialHealth();
    const timer = window.setInterval(() => void fetchInitialHealth(), 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => () => {
    if (previewRef.current?.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      if (!['image/jpeg', 'image/png', 'image/bmp', 'image/tiff'].includes(file.type)) {
        setError('Unsupported format. Choose a JPEG, PNG, BMP, or TIFF image.');
        return;
      }
      if (file.size > 10 * 1024 * 1024) {
        setError('This image exceeds the 10 MB upload limit.');
        return;
      }
      if (previewRef.current?.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
      const url = URL.createObjectURL(file);
      previewRef.current = url;
      setSelectedFile(file);
      setFileName(file.name);
      setPreviewUrl(url);
      setActiveSampleName(null);
      setAnalysisResult(null);
      setExplainResult(null);
      setError(null);
    }
  };

  const handleSelectSample = async (sample: typeof PRESET_SAMPLES[0]) => {
    try {
      const res = await fetch(sample.path);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      if (previewRef.current?.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
      previewRef.current = sample.path;
      setSelectedFile(blob);
      setFileName(sample.name);
      setPreviewUrl(sample.path);
      setActiveSampleName(sample.name);
      setAnalysisResult(null);
      setExplainResult(null);
      setError(null);
    } catch (err: any) {
      setError(`Failed to load preset sample: ${err.message}`);
    }
  };

  const handleClearSelection = () => {
    if (previewRef.current?.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
    previewRef.current = null;
    setSelectedFile(null);
    setPreviewUrl(null);
    setFileName('');
    setActiveSampleName(null);
    setAnalysisResult(null);
    setExplainResult(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleRunAnalysis = async (forceExplain = false) => {
    if (!selectedFile) return;
    const withExplain = forceExplain || includeExplain;
    setIsRunning(true);
    setError(null);
    try {
      if (withExplain) {
        const res = await explainImage(selectedFile);
        setExplainResult(res);
        setAnalysisResult(res);
        if (forceExplain) setActiveTab('explain');
      } else {
        const res = await analyzeImage(selectedFile);
        setAnalysisResult(res);
        setActiveTab('analyze');
      }
    } catch (err: any) {
      setError(
        err.message ||
          (withExplain
            ? 'Analysis & explanation failed. Verify the backend API is running.'
            : 'Analysis failed. Verify the backend API is running.')
      );
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <div className="min-h-dvh bg-grain text-ink flex flex-col font-sans selection:bg-mint/25 selection:text-mint-bright">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:px-3 focus:py-1.5 focus:rounded-md focus:bg-mint focus:text-mint-ink focus:text-xs focus:font-semibold"
      >
        Skip to workspace
      </a>

      {/* Top Header */}
      <header className="min-h-[68px] py-2.5 border-b border-border-hairline bg-canvas/90 backdrop-blur-md sticky top-0 z-40 px-4 sm:px-7 lg:px-10 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3.5 min-w-0">
          <div className="w-10 h-10 rounded-lg bg-mint-surface border border-mint-dim flex items-center justify-center shrink-0">
            <Brain className="w-5 h-5 text-mint" strokeWidth={1.75} aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2.5 flex-wrap">
              <h1 className="font-display text-[15px] sm:text-base font-bold tracking-[-0.02em] text-ink-strong">
                BrainTumor AI Workstation
              </h1>
              <Badge variant="mint">Research Prototype</Badge>
            </div>
            <p className="text-[11px] text-ink-muted mt-0.5">
              BRISC 2025 Multi-Class Classifier & Vanilla U-Net Segmenter
            </p>
          </div>
        </div>

        {/* Server & Engine Telemetry */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div
            aria-live="polite"
            className="hidden sm:flex items-center gap-2.5 px-3 py-1.5 rounded-lg bg-surface border border-border-hairline text-xs"
          >
            <Server className="w-3.5 h-3.5 text-ink-muted" strokeWidth={1.75} aria-hidden="true" />
            <span className="text-ink-muted text-[11px]">Backend API</span>
            {health ? (
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-mint font-medium tabular-nums">
                <span className="w-1.5 h-1.5 rounded-full bg-mint" aria-hidden="true" />
                ONLINE (v{health.version})
              </span>
            ) : healthError ? (
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-rose-400 font-medium">
                <span className="w-1.5 h-1.5 rounded-full bg-rose-400" aria-hidden="true" />
                OFFLINE
              </span>
            ) : (
              <span className="font-mono text-[11px] text-ink-muted">CONNECTING…</span>
            )}
            <Button
              variant="ghost"
              size="icon"
              onClick={loadHealth}
              title="Refresh backend status"
              aria-label="Refresh backend status"
              className="ml-0.5 min-w-[28px] min-h-[28px]"
            >
              <RefreshCw className="w-3.5 h-3.5" strokeWidth={1.75} />
            </Button>
          </div>

          <a
            href="/api/docs"
            target="_blank"
            rel="noreferrer"
            aria-label="Open FastAPI documentation in new tab"
            className="min-h-[36px] px-2.5 py-1.5 rounded-lg text-xs text-ink-muted hover:text-mint hover:bg-surface border border-transparent hover:border-border-hairline inline-flex items-center gap-1.5 transition"
          >
            <span className="hidden md:inline">FastAPI Docs</span>
            <ExternalLink className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
          </a>
        </div>
      </header>

      {/* Main Workspace Layout */}
      <div className="flex-1 flex flex-col lg:flex-row">
        {/* Left Sidebar: Upload & Presets */}
        <aside className="w-full lg:w-[310px] border-b lg:border-b-0 lg:border-r border-border-hairline bg-sidebar/85 p-5 sm:p-6 flex flex-col gap-6 shrink-0">
          {/* Uploader Box */}
          <div>
            <label className="text-[11px] font-semibold uppercase tracking-[0.08em] text-ink-muted block mb-2.5">
              Input MRI upload
            </label>
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept="image/jpeg,image/png,image/bmp,image/tiff"
              className="hidden"
            />
            <div
              role="button"
              tabIndex={0}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const file = e.dataTransfer.files[0];
                if (!file) return;
                const transfer = new DataTransfer();
                transfer.items.add(file);
                if (fileInputRef.current) {
                  fileInputRef.current.files = transfer.files;
                  fileInputRef.current.dispatchEvent(new Event('change', { bubbles: true }));
                }
              }}
              className={cn(
                'border border-dashed rounded-xl p-5 text-center cursor-pointer transition-all group',
                isDragging
                  ? 'border-mint bg-mint-surface'
                  : 'border-border-subtle bg-surface/70 hover:border-mint/60 hover:bg-surface-elevated'
              )}
            >
              <div className="w-9 h-9 rounded-lg bg-surface-elevated border border-border-hairline flex items-center justify-center mx-auto group-hover:border-mint-dim transition-colors">
                <Upload className="w-4 h-4 text-ink-muted group-hover:text-mint transition-colors" strokeWidth={1.75} />
              </div>
              <p className="mt-2.5 text-xs font-medium text-ink">
                {isDragging ? 'Drop MRI slice to upload' : 'Browse or drop MRI slice'}
              </p>
              <p className="text-[11px] text-ink-muted mt-1 font-mono">
                JPEG, PNG, BMP, TIFF · Max 10 MB
              </p>
            </div>

            {selectedFile && (
              <div className="mt-3 p-2.5 rounded-lg bg-surface border border-border-hairline flex items-center gap-2.5">
                <FileImage className="w-4 h-4 text-mint shrink-0" strokeWidth={1.75} aria-hidden="true" />
                <div className="flex-1 min-w-0">
                  <div className="text-xs font-medium text-ink truncate">{fileName}</div>
                  <div className="text-[10px] font-mono text-ink-muted tabular-nums">
                    {(selectedFile.size / 1024).toFixed(1)} KB
                  </div>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={handleClearSelection}
                  title="Clear selected image"
                  aria-label="Clear selected image"
                >
                  <X className="w-3.5 h-3.5" strokeWidth={1.75} />
                </Button>
              </div>
            )}
          </div>

          {/* Action Trigger */}
          <div className="space-y-3">
            <Button
              variant="primary"
              onClick={() => void handleRunAnalysis(false)}
              disabled={!selectedFile || isRunning}
              className="w-full"
            >
              {isRunning ? (
                <>
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" strokeWidth={2} />
                  <span>{includeExplain ? 'Running Analysis & Overlays…' : 'Computing Inference…'}</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-mint-ink" strokeWidth={2} />
                  <span>Run Analysis</span>
                </>
              )}
            </Button>

            <label className="flex items-center gap-2.5 px-1 text-xs text-ink-secondary cursor-pointer select-none">
              <input
                type="checkbox"
                checked={includeExplain}
                onChange={(e) => setIncludeExplain(e.target.checked)}
                disabled={isRunning}
                className="w-3.5 h-3.5 rounded border-border-subtle bg-surface accent-mint cursor-pointer"
              />
              <span>Include Grad-CAM & overlays</span>
            </label>
          </div>

          {/* Sample Preset Library */}
          <div>
            <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-ink-muted block mb-2.5">
              Quick test gallery
            </span>
            <div className="grid grid-cols-2 gap-2">
              {PRESET_SAMPLES.map((sample) => {
                const isSelected = activeSampleName === sample.name;
                return (
                  <button
                    type="button"
                    key={sample.name}
                    onClick={() => handleSelectSample(sample)}
                    aria-pressed={isSelected}
                    className={cn(
                      'p-2.5 rounded-lg border text-left transition-all flex flex-col gap-0.5 cursor-pointer active:scale-[0.98]',
                      isSelected
                        ? 'bg-mint-surface border-mint-dim text-ink-strong'
                        : 'bg-surface/70 hover:bg-surface-elevated border-border-hairline hover:border-border-subtle text-ink-secondary'
                    )}
                  >
                    <span className="text-xs font-semibold truncate">{sample.label}</span>
                    <span className="text-[10px] font-mono text-ink-muted">{sample.modality}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Engine Health Stats */}
          {health && (
            <Card className="mt-auto bg-surface/80 p-3.5 text-[11px] space-y-2">
              <div className="text-[10px] font-semibold uppercase tracking-[0.08em] text-ink-muted flex items-center gap-1.5">
                <ShieldCheck className="w-3.5 h-3.5 text-mint" strokeWidth={1.75} aria-hidden="true" />
                <span>Model engine pipeline</span>
              </div>
              <div className="flex justify-between text-ink-secondary font-mono text-[10px]">
                <span>Classifier</span>
                <span className="text-mint">{health.models.classifier}</span>
              </div>
              <div className="flex justify-between text-ink-secondary font-mono text-[10px]">
                <span>Segmenter</span>
                <span className="text-mint">{health.models.segmenter}</span>
              </div>
              {typeof health.calibration === 'object' && (
                <div className="flex justify-between text-ink-secondary font-mono text-[10px] tabular-nums">
                  <span>Temperature (T)</span>
                  <span className="text-ink">{health.calibration.T.toFixed(3)}</span>
                </div>
              )}
            </Card>
          )}
        </aside>

        {/* Right Main Content */}
        <main id="main-content" className="flex-1 p-5 sm:p-7 lg:p-9 overflow-y-auto">
          <div className="max-w-[1240px] mx-auto space-y-6">
            {/* Navigation Tabs */}
            <nav
              role="tablist"
              aria-label="Workstation views"
              className="flex flex-wrap items-center gap-2 border-b border-border-hairline pb-3"
            >
              <button
                type="button"
                id="tab-analyze"
                role="tab"
                aria-selected={activeTab === 'analyze'}
                aria-controls="panel-analyze"
                onClick={() => setActiveTab('analyze')}
                className={cn(
                  'min-h-[40px] px-4 py-2 rounded-lg text-xs font-semibold tracking-[0.04em] uppercase transition-all cursor-pointer inline-flex items-center gap-2 active:scale-[0.98]',
                  activeTab === 'analyze'
                    ? 'bg-mint-surface text-mint border border-mint-dim'
                    : 'text-ink-muted hover:text-ink border border-transparent'
                )}
              >
                <FileCheck2 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>Diagnostic analysis</span>
              </button>
              <button
                type="button"
                id="tab-explain"
                role="tab"
                aria-selected={activeTab === 'explain'}
                aria-controls="panel-explain"
                onClick={() => setActiveTab('explain')}
                className={cn(
                  'min-h-[40px] px-4 py-2 rounded-lg text-xs font-semibold tracking-[0.04em] uppercase transition-all cursor-pointer inline-flex items-center gap-2 active:scale-[0.98]',
                  activeTab === 'explain'
                    ? 'bg-mint-surface text-mint border border-mint-dim'
                    : 'text-ink-muted hover:text-ink border border-transparent'
                )}
              >
                <Sparkles className="w-3.5 h-3.5 text-amber-400" strokeWidth={1.75} aria-hidden="true" />
                <span>Visual explanation & audit</span>
              </button>
            </nav>

            {/* Error Message */}
            {error && (
              <div
                role="alert"
                className="p-3.5 rounded-xl bg-rose-950/35 border border-rose-500/35 text-rose-200 text-xs flex items-center gap-3 animate-enter"
              >
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                <span className="flex-1">{error}</span>
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => setError(null)}
                  aria-label="Dismiss error"
                  className="text-rose-300/80 hover:text-rose-100 hover:bg-rose-900/40"
                >
                  <X className="w-3.5 h-3.5" strokeWidth={1.75} />
                </Button>
              </div>
            )}

            {/* Tab 1: Diagnostic Analysis */}
            {activeTab === 'analyze' && (
              <div id="panel-analyze" role="tabpanel" aria-labelledby="tab-analyze">
                {isRunning && !analysisResult ? (
                  <AnalysisSkeleton />
                ) : analysisResult && previewUrl ? (
                  <AnalysisView data={analysisResult} imageUrl={previewUrl} />
                ) : (
                  <section className="rounded-2xl border border-border-hairline bg-surface/65 p-8 sm:p-12 flex flex-col items-start justify-center min-h-[380px]">
                    <div className="max-w-lg space-y-4">
                      <div className="w-11 h-11 rounded-xl bg-mint-surface border border-mint-dim flex items-center justify-center">
                        <Brain className="w-5 h-5 text-mint" strokeWidth={1.75} aria-hidden="true" />
                      </div>
                      <h2 className="font-display text-xl sm:text-2xl font-bold tracking-[-0.02em] text-ink-strong text-balance">
                        Ready to evaluate an axial brain MRI slice
                      </h2>
                      <p className="text-sm text-ink-muted leading-relaxed max-w-[54ch]">
                        Select a BRISC test sample or upload a local slice from the sidebar, then run the dual-stage classifier and U-Net segmenter.
                      </p>
                      <div className="pt-2 flex flex-wrap items-center gap-2.5">
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => fileInputRef.current?.click()}
                        >
                          <Upload className="w-3.5 h-3.5 text-mint" strokeWidth={1.75} />
                          <span>Upload MRI slice</span>
                        </Button>
                        {selectedFile && (
                          <Button
                            variant="primary"
                            size="sm"
                            onClick={() => void handleRunAnalysis(false)}
                          >
                            <span>Analyze {fileName}</span>
                            <ArrowRight className="w-3.5 h-3.5" strokeWidth={2} />
                          </Button>
                        )}
                      </div>
                    </div>
                  </section>
                )}
              </div>
            )}

            {/* Tab 2: Visual Explanation */}
            {activeTab === 'explain' && (
              <div id="panel-explain" role="tabpanel" aria-labelledby="tab-explain">
                {isRunning && !explainResult ? (
                  <ExplainSkeleton />
                ) : explainResult && previewUrl ? (
                  <ExplainViewer
                    explainData={explainResult}
                    originalImageUrl={previewUrl}
                  />
                ) : (
                  <section className="rounded-2xl border border-border-hairline bg-surface/65 p-8 sm:p-12 flex flex-col items-start justify-center min-h-[380px]">
                    <div className="max-w-lg space-y-4">
                      <div className="w-11 h-11 rounded-xl bg-amber-950/30 border border-amber-500/30 flex items-center justify-center">
                        <Sparkles className="w-5 h-5 text-amber-400" strokeWidth={1.75} aria-hidden="true" />
                      </div>
                      <h2 className="font-display text-xl sm:text-2xl font-bold tracking-[-0.02em] text-ink-strong text-balance">
                        Spatial Grad-CAM and segmentation audit
                      </h2>
                      <p className="text-sm text-ink-muted leading-relaxed max-w-[54ch]">
                        Generate class-activation heatmaps, overlay tumor segmentation boundaries, and inspect the explanatory audit log.
                      </p>
                      {selectedFile && (
                        <div className="pt-2">
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() => void handleRunAnalysis(true)}
                          >
                            <Sparkles className="w-3.5 h-3.5 text-amber-400" strokeWidth={1.75} />
                            <span>Compute explanation for {fileName}</span>
                          </Button>
                        </div>
                      )}
                    </div>
                  </section>
                )}
              </div>
            )}

            {/* Standing Clinical Disclaimer */}
            <footer className="pt-5 border-t border-border-hairline">
              <DisclaimerBanner />
            </footer>
          </div>
        </main>
      </div>
    </div>
  );
};

export default App;
