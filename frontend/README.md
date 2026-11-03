# BrainTumor Web Frontend (React + Vite + Tailwind CSS)

Modern clinical research workstation frontend replacing the legacy Streamlit UI. Communicates directly with the backend FastAPI service (`app/api/main.py`).

## Architecture & Features

- **Modern Tech Stack**: React 19, TypeScript, Vite, Tailwind CSS v4, Lucide Icons.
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

## Running Locally

### 1. Start the FastAPI Backend
```bash
# In the repository root
$env:PYTHONPATH="src;app/api"
python -m uvicorn main:app --app-dir app/api --port 8000
```

### 2. Start the Frontend Development Server
```bash
cd frontend
npm run dev
```

The frontend will start at `http://localhost:5173` with reverse proxy to `http://localhost:8000/api`.

### 3. Production Build
```bash
cd frontend
npm run build
```
Built assets will be placed in `frontend/dist/`.
