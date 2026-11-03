# AGENTS.md — BrainTumor-MajorProject

## Routing
- General development → global engineering core (`git-safety`, `root-cause-debugging`, `architecture-impact-analysis`, `evidence-verification`, `performance-engineering`, `release-engineering`).
- Planning-heavy tasks → Spec Kit (`specify`), structured implementation via Superpowers; Taskmaster only if it adds value (currently blocked: no API key).
- Frontend/demo work → `design-taste-frontend` or `ui-ux-pro-max` for direction, `impeccable` for critique, Emil skills for motion, `browser-verification` + Playwright for real browser checks.
- Security work → `semgrep`, `supply-chain-risk-auditor`, `audit-context-building`, `differential-review`; active testing only on owned/local targets with approval.
- BrainTumor work → `bt-*` project skills (dataset, preprocessing, imaging, evaluation, leakage, bundles, XAI, segmentation, domain-shift, reproducibility, safety).
- Memory → `project-memory` (RationaleVault-integrated, no second DB).
- Verification gate → `verification-before-completion`: no success claim without fresh evidence.

## Frozen constraints (confirm in-repo, never overwrite silently)
- Locked test protocol (`configs/deployment/test_lock.yaml`), split (`configs/data/split.yaml`).
- Preprocessing contracts (`configs/preprocessing/`); E1b values confirmed against `cls_baseline.yaml`.
- Seeds 42, 43, 44 for the three-seed campaign; CLS/SEG/ROB experiment separation.
- Research software framing: no clinical diagnostic claims (`bt-medical-ai-safety`).

## Roles
- `bt-researcher`: scoped dataset/experiment changes in this repo.
- `bt-evidence-reviewer`: read-only evidence verification (no write/edit).
