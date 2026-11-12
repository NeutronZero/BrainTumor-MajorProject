# User Guide — SB-1.x System (research prototype, not clinical)

## What the system does

Accepts a brain-MRI slice image and returns: predicted class with
calibrated confidence, tumor segmentation + bbox/centroid/area when present,
a system state, and descriptive engineering-observer signals (input
quality, perturbation consistency, reliability summary, visual explanation).

## Reading a result

1. **Model output** (the prediction): class, confidence, classification
   state. `uncertain` means the frozen confidence rule did not pass.
2. **System state**: healthy / tumor_localized / tumor_unlocalized /
   uncertain / degraded, by frozen precedence. `tumor_unlocalized` means a
   tumor class was predicted but no region segmented — a documented
   limitation case, not an error.
3. **Observers** (never change the above): quality verdict, consistency
   agreement, reliability stable/review + basis, Grad-CAM overlay.
4. **Limitations** travel with every report: single-dataset validity,
   noise sensitivity, glioma lower tail, no clinical meaning.

## User Interfaces

### 1. React Clinical Research Workstation (`frontend/`)
A modern web interface designed for research workflow inspection:
- **Verdict-First Diagnostic Status**: System badges (`HEALTHY`, `TUMOR LOCALIZED`, `TUMOR UNLOCALIZED`, `UNCERTAIN`, `DEGRADED`).
- **Confidence Gauge**: Calibrated prediction confidence with probability breakdown for Glioma, Meningioma, Pituitary, and No Tumor.
- **Engineering Observers**:
  - Input Quality Tile (Q01–Q09 validation checks).
  - Perturbation Consistency Tile (UNC-001 probe agreement, \(k=8, \sigma=0.05\)).
  - Reliability Assessment Tile (REL-001 stability synthesis).
- **Explanation View**: Original MRI slice, Grad-CAM activation heatmap, and U-Net segmentation overlay with CAM mass within bounding box metrics.
- **Test Gallery**: Quick presets from the retrospective BRISC 2025 split.

### 2. Streamlit Explorer (`app/streamlit/`)
In-process exploratory interface for rapid interactive validation and parameter inspection.

## Running locally

```powershell
# 1. Environment & Dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.lock
python scripts/fetch_models.py

# 2. Start the Backend API (port 8000)
python scripts/launch.py api
# or: python -m uvicorn main:app --app-dir app/api --host 127.0.0.1 --port 8000

# 3. Start the React Frontend (port 5173)
cd frontend
npm install
npm run dev

# 4. (Alternative) Start the Streamlit UI (port 8501)
python scripts/launch.py ui
# or: python -m streamlit run app/streamlit/app.py

# 5. Run Verification Suites
python scripts/reproducibility_check.py
python -m pytest -q   # 149 tests across unit, integration, and regression suites
python scripts/release/verify_manifest.py   # 35/35 integrity checks
```

Weights ship via Git LFS (`checkpoints/*/best.pt`); BRISC bytes are external
(Kaggle `briscdataset/brisc2025`) and required only for training/evaluation
reproduction — inference and CI run on synthetic inputs.
