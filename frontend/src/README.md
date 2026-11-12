# Frontend Application Core (`frontend/src`)

Core application package for the BrainTumor Clinical Research Workstation. Contains the top-level application shell, state management, HTTP client services, TypeScript data contracts, styling tokens, and presentation components.

## Overview

This package coordinates the client-side user experience, routing inference requests to the backend FastAPI service and managing the diagnostic workflow:
- `App.tsx`: Central workstation shell managing tab navigation (`DIAGNOSTIC ANALYSIS` vs `VISUAL EXPLANATION & AUDIT`), file drag-and-drop, sample presets, inference state, and health telemetry polling.
- `api.ts`: Typed HTTP communication layer wrapping `fetch` for backend endpoints (`/api/health`, `/api/analyze`, `/api/explain`).
- `types.ts`: TypeScript data contracts strictly mirroring backend FastAPI Pydantic schemas.
- `main.tsx`: React DOM client entrypoint mounting `<App />` in `React.StrictMode`.
- `index.css`: Dark clinical theme styling, Tailwind CSS v4 directives, custom font imports, and responsive layout overrides.
- `components/`: Modular presentational UI library.

## Interface

### Application Shell & API Services

```typescript
// Top-level application shell
export const App: React.FC;

// Backend API client (api.ts)
export async function checkHealth(): Promise<HealthResponse>;
export async function analyzeImage(file: File | Blob): Promise<AnalyzeResponse>;
export async function explainImage(file: File | Blob): Promise<ExplainResponse>;
```

### Key Data Contracts (`types.ts`)

- `AnalyzeResponse`: Classifier prediction, calibrated confidence, class posterior probabilities, segmentation localization (bounding box, centroid, area), engineering observers (quality, consistency, reliability), and resolved `system_state`.
- `ExplainResponse`: Extends `AnalyzeResponse` with Grad-CAM activation overlays, U-Net segmentation masks, CAM mass overlap metric, and formatted clinical audit logs.
- `HealthResponse`: Backend health status, loaded model checkpoints (`classifier`, `segmenter`), calibration temperature `T`, and system version.

## Subdirectories & Boundaries

- [Components](./components/README.md): Modular presentational components for diagnostic cards, observer tiles, status badges, and explanation viewers.

## Invariants

- **Input Validation**: Uploaded scans must be valid MIME types (`image/jpeg`, `image/png`, `image/bmp`, `image/tiff`) and strictly <= 10 MB in file size.
- **Memory Management**: All blob object URLs generated via `URL.createObjectURL` are strictly revoked via `URL.revokeObjectURL` on image replacement or component unmount to prevent browser memory leaks.
- **Health Monitoring**: Application polls `/api/health` every 30,000 ms to display real-time backend pipeline readiness.
- **State Consistency**: Running the `Explain` pipeline automatically synchronizes the analysis result state to maintain parity across view tabs.
- **Contract Parity**: Interfaces in `types.ts` strictly adhere to the schemas defined in backend routers (`app/api/routers/`).

## Side Effects

- **Network I/O**: Performs HTTP GET requests for health telemetry and sample presets; performs HTTP POST multipart/form-data uploads to `/api/analyze` and `/api/explain`.
- **Browser Window & DOM**: Window interval timer for health check polling; object URL creation and revocation in the browser memory registry.

## Verification

```bash
cd frontend
npm run build   # Type-check with tsc -b and bundle via vite
npm run lint    # Static code analysis with oxlint
node verify_browser.mjs  # End-to-end browser verification
```
