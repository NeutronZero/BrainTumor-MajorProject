# BrainTumor Web Frontend (React + Vite + Tailwind CSS)

Modern clinical research workstation frontend replacing the legacy Streamlit UI. Communicates directly with the backend FastAPI service (`app/api/main.py`) to provide real-time dual-stage inference, calibrated confidence visualization, engineering observer telemetry, and visual explanation audits.

## Architecture & Features

- **Modern Tech Stack**: React 19, TypeScript, Vite 8, Tailwind CSS v4, Lucide Icons.
- **Verdict-First Diagnostic Display**:
  - Semantic system status badges (`HEALTHY`, `TUMOR LOCALIZED`, `TUMOR UNLOCALIZED`, `UNCERTAIN`, `DEGRADED`).
  - Calibrated model confidence gauge with class breakdown (Glioma, Meningioma, Pituitary, No Tumor).
  - Localization bounding boxes, centroids, and pixel area metrics.
- **Engineering Observers**:
  - **Quality (Q01–Q09)** verification status tile.
  - **Consistency (UNC-001)** perturbation stability tile (\(k=8, \sigma=0.05\)).
  - **Reliability synthesis** telemetry tile.
- **Visual Explanation & Audit View**:
  - Side-by-side view of original MRI slice, Grad-CAM class activation heatmap, and ResNet U-Net segmentation overlay.
  - CAM mass inside bounding box measurement.
  - Formatted audit text report.
- **Test Gallery**:
  - One-click testing presets from the retrospective BRISC 2025 test split (`sample_glioma.jpg`, `sample_meningioma.jpg`, `sample_pituitary.jpg`, `sample_notumor.jpg`).
- **Medical Safety Protocol**:
  - Persistent research use disclaimers on every view and report.

## Subdirectories & Boundaries

- [src](./src/README.md): Core application source package.
  - [components](./src/components/README.md): Presentational components for diagnostic cards, observer tiles, status badges, and explanation viewers.
- `public/`: Static distribution assets, application favicon, and retrospective BRISC 2025 test sample scans (`samples/*.jpg`).

## Invariants

- Development reverse proxy routes `/api/*` to `http://localhost:8000/*` with `/api` prefix stripped.
- Node 18+ runtime requirement, Vite 8 bundler, React 19, TypeScript 6 verbatim module syntax.
- Strict research prototype software classification: not certified for medical diagnostic use.

## Side Effects

- Network reverse proxy forwarding between localhost:5173 and localhost:8000.
- Filesystem output during production builds (`dist/`) and Playwright test artifacts (`screenshots/`).

## Verification

```bash
cd frontend
npm run lint    # Oxlint linting
npm run build   # Typecheck (tsc -b) & Vite build -> frontend/dist/
node verify_browser.mjs  # Playwright automated browser verification
```
