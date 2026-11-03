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
  AlertCircle
} from 'lucide-react';
import type { AnalyzeResponse, ExplainResponse, HealthResponse } from './types';
import { checkHealth, analyzeImage, explainImage } from './api';
import { AnalysisView } from './components/AnalysisView';
import { ExplainViewer } from './components/ExplainViewer';
import { DisclaimerBanner } from './components/DisclaimerBanner';

const PRESET_SAMPLES = [
  { name: 'Glioma (T1)', path: '/samples/sample_glioma.jpg', label: 'Glioma' },
  { name: 'Meningioma (T1)', path: '/samples/sample_meningioma.jpg', label: 'Meningioma' },
  { name: 'Pituitary (T1)', path: '/samples/sample_pituitary.jpg', label: 'Pituitary' },
  { name: 'No Tumor (Control)', path: '/samples/sample_notumor.jpg', label: 'No Tumor' },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'analyze' | 'explain'>('analyze');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const previewRef = useRef<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | Blob | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>('');

  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isExplaining, setIsExplaining] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);
  const [explainResult, setExplainResult] = useState<ExplainResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Poll or check health on load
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
    void loadHealth();
    const timer = window.setInterval(() => void loadHealth(), 30000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => () => {
    if (previewRef.current?.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      if (!['image/jpeg', 'image/png', 'image/bmp', 'image/tiff'].includes(file.type)) {
        setError('Choose a JPEG, PNG, BMP, or TIFF image.');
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
      setAnalysisResult(null);
      setExplainResult(null);
      setError(null);
    }
  };

  const handleSelectSample = async (sample: typeof PRESET_SAMPLES[0]) => {
    try {
      const res = await fetch(sample.path);
      const blob = await res.blob();
      if (previewRef.current?.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
      previewRef.current = sample.path;
      setSelectedFile(blob);
      setFileName(sample.name);
      setPreviewUrl(sample.path);
      setAnalysisResult(null);
      setExplainResult(null);
      setError(null);
    } catch (err: any) {
      setError(`Failed to load preset sample: ${err.message}`);
    }
  };

  const handleRunAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      const res = await analyzeImage(selectedFile);
      setAnalysisResult(res);
      setActiveTab('analyze');
    } catch (err: any) {
      setError(err.message || 'Analysis failed');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleRunExplain = async () => {
    if (!selectedFile) return;
    setIsExplaining(true);
    setError(null);
    try {
      const res = await explainImage(selectedFile);
      setExplainResult(res);
      // Also sync analysis result
      setAnalysisResult(res);
      setActiveTab('explain');
    } catch (err: any) {
      setError(err.message || 'Explanation failed');
    } finally {
      setIsExplaining(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#070A0F] text-slate-100 flex flex-col font-sans selection:bg-cyan-500/30">
      {/* Top Header */}
      <header className="h-16 border-b border-slate-800/80 bg-slate-950/70 backdrop-blur-md sticky top-0 z-40 px-6 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-600 to-teal-400 p-0.5 shadow-lg shadow-cyan-950/40">
            <div className="w-full h-full bg-slate-950 rounded-[10px] flex items-center justify-center">
              <Brain className="w-5 h-5 text-cyan-400" />
            </div>
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-white flex items-center gap-2">
              BrainTumor AI Workstation
              <span className="text-[10px] font-mono uppercase bg-cyan-950 border border-cyan-800 text-cyan-300 px-2 py-0.5 rounded-full font-semibold">
                Research Prototype
              </span>
            </h1>
            <p className="text-[11px] text-slate-400">
              BRISC 2025 Multi-Class Classifier & ResNet U-Net Segmenter
            </p>
          </div>
        </div>

        {/* Server & Engine Telemetry */}
        <div className="flex items-center gap-4">
          <div className="hidden sm:flex items-center gap-2.5 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs">
            <Server className="w-3.5 h-3.5 text-slate-400" />
            <span className="text-slate-400 text-[11px]">Backend API:</span>
            {health ? (
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-emerald-400 font-medium">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
                ONLINE (v{health.version})
              </span>
            ) : healthError ? (
              <span className="font-mono text-[11px] text-rose-400">
                OFFLINE
              </span>
            ) : (
              <span className="font-mono text-[11px] text-slate-400">CONNECTING…</span>
            )}
            <button
              onClick={loadHealth}
              title="Refresh status"
              className="ml-1 text-slate-400 hover:text-white transition"
            >
              <RefreshCw className="w-3 h-3" />
            </button>
          </div>

          <a
            href="/api/docs"
            target="_blank"
            rel="noreferrer"
            className="text-xs text-slate-400 hover:text-cyan-300 flex items-center gap-1 transition"
          >
            <span>FastAPI Docs</span>
            <ExternalLink className="w-3 h-3" />
          </a>
        </div>
      </header>

      {/* Main Workspace Layout */}
      <div className="flex-1 flex flex-col lg:flex-row overflow-hidden">
        {/* Left Sidebar: Upload & Presets */}
        <aside className="w-full lg:w-80 border-b lg:border-b-0 lg:border-r border-slate-800/80 bg-slate-950/40 p-5 flex flex-col gap-6 shrink-0">
          {/* Uploader Box */}
          <div>
            <label className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-2">
              Input MRI Upload
            </label>
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept="image/jpeg,image/png,image/bmp,image/tiff"
              className="hidden"
            />
            <div
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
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
              className={"border-2 border-dashed border-slate-800 hover:border-cyan-500/60 rounded-xl p-5 text-center cursor-pointer transition-all bg-slate-900/40 hover:bg-slate-900/80 group" + (isDragging ? ' border-cyan-400 bg-slate-900/80' : '')}
            >
              <Upload className="w-8 h-8 text-slate-400 group-hover:text-cyan-400 mx-auto transition-colors" />
              <p className="mt-2 text-xs font-medium text-slate-200">
                {isDragging ? 'Drop MRI slice to upload' : 'Click to browse or drop MRI slice'}
              </p>
              <p className="text-[10px] text-slate-400 mt-1">
                JPEG, PNG, BMP, TIFF (Max 10MB)
              </p>
            </div>

            {selectedFile && (
              <div className="mt-3 p-3 rounded-lg bg-slate-900 border border-slate-800 flex items-center gap-3">
                <FileImage className="w-4 h-4 text-cyan-400 shrink-0" />
                <div className="flex-1 min-w-0">
                  <div className="text-xs font-semibold text-slate-200 truncate">
                    {fileName}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {(selectedFile.size / 1024).toFixed(1)} KB
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Action Trigger Buttons */}
          <div className="space-y-2.5">
            <button
              onClick={handleRunAnalyze}
              disabled={!selectedFile || isAnalyzing || isExplaining}
              className="w-full py-2.5 px-4 rounded-xl font-semibold text-xs tracking-wide bg-gradient-to-r from-teal-500 to-cyan-500 hover:from-teal-400 hover:to-cyan-400 disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 flex items-center justify-center gap-2 shadow-lg shadow-cyan-950/50 transition-all cursor-pointer"
            >
              {isAnalyzing ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Computing Inference…</span>
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-slate-950" />
                  <span>Run Complete Analysis</span>
                </>
              )}
            </button>

            <button
              onClick={handleRunExplain}
              disabled={!selectedFile || isAnalyzing || isExplaining}
              className="w-full py-2.5 px-4 rounded-xl font-semibold text-xs tracking-wide bg-slate-800 hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed text-slate-200 border border-slate-700 flex items-center justify-center gap-2 transition-all cursor-pointer"
            >
              {isExplaining ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin text-amber-400" />
                  <span>Generating Heatmaps…</span>
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4 text-amber-400" />
                  <span>Explain (Grad-CAM & Seg)</span>
                </>
              )}
            </button>
          </div>

          {/* Sample Preset Library */}
          <div>
            <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 block mb-2.5">
              Quick Test Gallery (BRISC Test Set)
            </span>
            <div className="grid grid-cols-2 gap-2">
              {PRESET_SAMPLES.map((sample) => (
                <button
                  key={sample.name}
                  onClick={() => handleSelectSample(sample)}
                  className="p-2.5 rounded-lg bg-slate-900/60 hover:bg-slate-800 border border-slate-800 hover:border-slate-700 text-left transition flex flex-col gap-1 cursor-pointer"
                >
                  <span className="text-[11px] font-semibold text-slate-200 truncate">
                    {sample.label}
                  </span>
                  <span className="text-[9px] text-slate-400">Axial T1 MRI</span>
                </button>
              ))}
            </div>
          </div>

          {/* Engine Health Stats */}
          {health && (
            <div className="mt-auto p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-[11px] space-y-2">
              <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <ShieldCheck className="w-3.5 h-3.5 text-teal-400" />
                Model Engine Pipeline
              </div>
              <div className="flex justify-between text-slate-300 font-mono text-[10px]">
                <span>Classifier:</span>
                <span className="text-emerald-400">{health.models.classifier}</span>
              </div>
              <div className="flex justify-between text-slate-300 font-mono text-[10px]">
                <span>Segmenter:</span>
                <span className="text-emerald-400">{health.models.segmenter}</span>
              </div>
              {typeof health.calibration === 'object' && (
                <div className="flex justify-between text-slate-300 font-mono text-[10px]">
                  <span>Temperature (T):</span>
                  <span className="text-cyan-300">{health.calibration.T.toFixed(3)}</span>
                </div>
              )}
            </div>
          )}
        </aside>

        {/* Right Main Content */}
        <main className="flex-1 p-6 lg:p-8 overflow-y-auto space-y-6">
          {/* Navigation Tabs */}
          <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
            <button
              onClick={() => setActiveTab('analyze')}
              className={`px-5 py-2 rounded-lg text-xs font-semibold tracking-wider transition-all cursor-pointer flex items-center gap-2 ${
                activeTab === 'analyze'
                  ? 'bg-slate-800 text-cyan-300 border border-slate-700 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <FileCheck2 className="w-4 h-4" />
              <span>DIAGNOSTIC ANALYSIS</span>
            </button>
            <button
              onClick={() => setActiveTab('explain')}
              className={`px-5 py-2 rounded-lg text-xs font-semibold tracking-wider transition-all cursor-pointer flex items-center gap-2 ${
                activeTab === 'explain'
                  ? 'bg-slate-800 text-cyan-300 border border-slate-700 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Sparkles className="w-4 h-4 text-amber-400" />
              <span>VISUAL EXPLANATION & AUDIT</span>
            </button>
          </div>

          {/* Error Message */}
          {error && (
            <div className="p-4 rounded-xl bg-red-950/40 border border-red-500/40 text-red-200 text-xs flex items-center gap-3">
              <AlertCircle className="w-5 h-5 text-red-400 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {/* Tab 1: Diagnostic Analysis */}
          {activeTab === 'analyze' && (
            <div>
              {analysisResult && previewUrl ? (
                <AnalysisView data={analysisResult} imageUrl={previewUrl} />
              ) : (
                <div className="py-20 text-center flex flex-col items-center justify-center border border-dashed border-slate-800/80 rounded-2xl bg-slate-900/20">
                  <div className="w-16 h-16 rounded-2xl bg-slate-900 border border-slate-800 flex items-center justify-center mb-4 text-slate-400">
                    <Brain className="w-8 h-8 text-cyan-500/60" />
                  </div>
                  <h3 className="text-base font-bold text-slate-200">
                    No Scan Evaluated Yet
                  </h3>
                  <p className="text-xs text-slate-400 max-w-sm mt-1">
                    Upload an MRI slice or select one of the test scans from the left sidebar and click{' '}
                    <strong className="text-cyan-400">Run Complete Analysis</strong>.
                  </p>
                </div>
              )}
            </div>
          )}

          {/* Tab 2: Visual Explanation */}
          {activeTab === 'explain' && (
            <div>
              {explainResult && previewUrl ? (
                <ExplainViewer
                  explainData={explainResult}
                  originalImageUrl={previewUrl}
                />
              ) : (
                <div className="py-20 text-center flex flex-col items-center justify-center border border-dashed border-slate-800/80 rounded-2xl bg-slate-900/20">
                  <div className="w-16 h-16 rounded-2xl bg-slate-900 border border-slate-800 flex items-center justify-center mb-4 text-slate-400">
                    <Sparkles className="w-8 h-8 text-amber-500/60" />
                  </div>
                  <h3 className="text-base font-bold text-slate-200">
                    Visual Explanations Ready to Compute
                  </h3>
                  <p className="text-xs text-slate-400 max-w-sm mt-1">
                    Click{' '}
                    <strong className="text-amber-400">Explain (Grad-CAM & Seg)</strong> to synthesize
                    spatial activation heatmaps and segmentation overlays.
                  </p>
                </div>
              )}
            </div>
          )}

          {/* Standing Clinical Disclaimer */}
          <div className="pt-6 border-t border-slate-800/80">
            <DisclaimerBanner />
          </div>
        </main>
      </div>
    </div>
  );
};

export default App;
