# Frontend UI Components (`frontend/src/components`)

Presentational and interactive UI component library for the BrainTumor Clinical Research Workstation. Renders multi-modal diagnostic classification, visual explanations (Grad-CAM heatmaps and ResNet U-Net segmentation masks), system status indicators, engineering observer telemetry, and clinical safety disclaimers.

## Overview

This package contains modular React components responsible for visualizing model inferences and auditing outputs from the backend `InferenceService`:
- `AnalysisView.tsx`: Primary diagnostic dashboard displaying class verdict, calibrated confidence gauge, posterior probabilities, localization bounding box/centroid metrics, and engineering observers.
- `ExplainViewer.tsx`: Tri-panel visual explanation viewer comparing the raw MRI slice, Grad-CAM class activation overlay, and U-Net segmentation mask with bounding box overlap telemetry, plus explanatory audit logs.
- `SystemStateBadge.tsx`: Semantic status badge communicating resolved system states (`HEALTHY`, `TUMOR LOCALIZED`, `TUMOR UNLOCALIZED`, `UNCERTAIN`, `DEGRADED`).
- `ObserverTile.tsx`: Status card for engineering observers (Input Quality Q01–Q09, Perturbation Consistency UNC-001, and Reliability Synthesis REL-001).
- `DisclaimerBanner.tsx`: Persistent medical AI safety banner enforcing research-use-only protocol.

## Interface

### Exported Components

| Component | Props | Description |
|---|---|---|
| `AnalysisView` | `{ data: AnalyzeResponse, imageUrl: string }` | Full diagnostic analysis card, confidence gauge, probability bars, localization specs, and observer cards. |
| `ExplainViewer` | `{ explainData: ExplainResponse, originalImageUrl: string }` | Visual explanation suite with 3-panel comparison (raw slice, Grad-CAM, segmentation mask) and clinical audit report. |
| `SystemStateBadge` | `{ state: string }` | Semantic badge with status glyph and styling corresponding to system diagnostic state. |
| `ObserverTile` | `{ label: string, value: string, detail: string, status: 'good' \| 'warning' \| 'alert' \| 'neutral' }` | Telemetry indicator tile with animated status light and metric detail. |
| `DisclaimerBanner` | `{ text?: string }` | Medical device warning banner with standard research-only disclaimer text. |

## Invariants

- **Pure Presentation**: All components are pure presentational functions; no component initiates network requests, mutates global variables, or touches browser storage directly.
- **Color Palette Consistency**: Class predictions map deterministically to high-contrast colors (`glioma` → orange, `meningioma` → amber, `pituitary` → emerald, `notumor` → teal).
- **Exhaustive State Handling**: All system states (`healthy`, `tumor_localized`, `tumor_unlocalized`, `uncertain`, `degraded`) map to distinct glyphs and color treatments, with a neutral fallback for unknown states.
- **Degraded Fallback Tolerance**: Both `AnalysisView` and `ExplainViewer` render informative fallback states when segmentation masks or Grad-CAM overlays are absent in degraded system modes.
- **Medical AI Safety Enforcement**: Safety notices and disclaimer banners are persistently visible across all diagnostic views.

## Side Effects

- Pure React DOM rendering with zero side effects.
- Base64 image decoding handled natively by the browser for Grad-CAM and segmentation overlay images.

## Verification

```bash
cd frontend
npm run build   # Type-checks via tsc -b and validates component tree
npm run lint    # Static analysis via oxlint
node verify_browser.mjs  # Playwright visual rendering checks
```
