# `app/streamlit`

## Overview
Standalone Streamlit direct-call clinical research console ("clinical console"). Designed for rapid exploratory MRI slice evaluation, visual overlay inspection (Grad-CAM and U-Net segmentations), and observation of quality and consistency telemetry.

## Interface
- `app.py`: Main executable Streamlit application.
  - `build_payload(svc: InferenceService, data: bytes) -> dict`: In-process analysis pipeline matching API output schema.
  - `render_result(st, payload: dict, image_bytes: bytes | None = None) -> None`: Detailed metric inspection view.
  - `_render_result_card(st, payload: dict, image_bytes: bytes) -> None`: Verdict-first styled presentation card.
  - `render_explanation(st, payload: dict, image_bytes: bytes | None = None) -> None`: Visual overlay presentation for Grad-CAM and segmentation.

## Invariants
- Completely offline and in-process: does not make network calls or depend on FastAPI.
- Observers are strictly segregated from model outputs: consistency checks do not alter `system_state`.
- Non-clinical research disclaimer is persistently visible on the sidebar, result views, and page footer.
- Uploaded files are subject to MIME sniffing and 10MB limits.

## Side Effects
- Caches model weights in memory using `@st.cache_resource`.
- Manages user session state via `st.session_state` (`bt_payload`, `bt_image_bytes`, `bt_explain`).

## Verification
```bash
python scripts/launch.py ui
streamlit run app/streamlit/app.py
```
