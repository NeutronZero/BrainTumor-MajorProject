export interface ClassProbabilities {
  [className: string]: number;
}

export interface Localization {
  bbox: [number, number, number, number] | null;
  centroid: [number, number] | null;
  area_pixels: number;
}

export interface QualityReport {
  verdict: 'accept' | 'reject' | 'flag';
  failed: string[];
  facts?: Record<string, unknown>;
  disclaimer: string;
}

export interface ConsistencyReport {
  k: number;
  sigma: number;
  clean_pred: string;
  agreement_fraction: number;
  flagged: boolean;
  disclaimer: string;
}

export interface ReliabilityReport {
  classification: Record<string, unknown>;
  consistency: Record<string, unknown>;
  quality: Record<string, unknown>;
  segmentation: Record<string, unknown>;
  localization: Record<string, unknown>;
  reliability: {
    summary: 'stable' | 'uncertain' | 'degraded' | string;
    clinical_meaning: string;
    basis: string[];
  };
  system_state_unchanged: string;
  disclaimer: string;
}

export interface GradCamResult {
  overlay_png_b64?: string;
  target_layer?: string;
  raw_heatmap_b64?: string;
}

export interface SegmentationVisResult {
  overlay_png_b64?: string;
  mask_png_b64?: string;
  focus_in_bbox?: number;
}

export interface AnalyzeResponse {
  predicted_class: 'glioma' | 'meningioma' | 'pituitary' | 'notumor';
  probabilities: ClassProbabilities;
  confidence: number;
  classification_state: 'confident' | 'uncertain' | string;
  segmentation_state: 'nonempty' | 'empty' | 'unavailable' | string;
  localization: Localization;
  warnings: string[];
  system_state: 'healthy' | 'tumor_localized' | 'tumor_unlocalized' | 'uncertain' | 'degraded';
  quality: QualityReport;
  consistency?: ConsistencyReport;
  reliability: ReliabilityReport;
  disclaimer: string;
  error?: string;
  detail?: string;
}

export interface ExplainResponse extends AnalyzeResponse {
  gradcam: GradCamResult;
  segmentation_vis?: SegmentationVisResult | null;
  report_text: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  models: {
    classifier: string;
    segmenter: string;
  };
  calibration: {
    T: number;
    tau1: number;
    tau2: number;
  } | string;
  version: string;
  integrity?: {
    artifacts: Record<string, string | null>;
    all_present: boolean;
  };
  disclaimer: string;
}
