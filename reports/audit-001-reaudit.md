# Reaudit — audit-001 (HEAD 67dc586, worktree diff)

Date: 2026-10-10. No new commits since prior audit. Scope: 9 modified + untracked `app/api/dependencies.py`, `app/api/routers/`, plus new untracked `.opencode/`, `.playwright-mcp/`, `AGENTS.md`.
Fresh evidence: `pytest --collect-only -q` = 134 collected, 0 errors; `ruff check src app tests` = clean.

## Status vs prior audit

| Prior | Status |
|---|---|
| H1 raw-path Prometheus label | OPEN (`app/api/main.py:248`) |
| H2 declared-size trust + unbounded read | OPEN (`app/api/dependencies.py:49-72`, `routers/classification.py:98-105`) |
| Headers bypass 401/429/504 | OPEN, now critical (`app/api/main.py:251-254`) |
| Silent 500s, split-brain _service, import gate, timeout, fragile imports | OPEN, worsened by split |
| basicConfig at import | OPEN, new (`service.py:72`) |
| Reports PNG intent, outputs no-growth, LFS match | CLOSED (intentional) |
| `.env.example` negation | OPEN, dangling (no file on disk) |

## Findings (ranked)

1. HIGH — H2 open: `_upload_size` trusts `file.size`, `read()` unbounded, gates post-parse (Starlette parses first). Fix: `read(_LIMIT+1)` + re-verify + Content-Length middleware.
2. HIGH — H1 open: `REQUEST_LATENCY.labels(endpoint=request.url.path)` on all paths incl 404s. Fix: allowlist/`route.path`.
3. CRITICAL/HIGH — `SecurityHeadersMiddleware` innermost, missing on 401/429/504. Fix: register last (outermost).
4. MEDIUM — `_error_response` no logging/request-id across 9 handlers. Fix: `logger.exception` server-side, generic client envelope.
5. MEDIUM — `_service` split-brain: 5 bindings (`dependencies`, 3 routers, `main`); patching one misses others. Fix: `get_service()` accessor + identity test.
6. MEDIUM — import-time `_require_auth` + frozen env (`_API_TOKEN`, `_TIMEOUT`, `_MAX_REQUESTS`). Fix: lifespan/startup check.
7. MEDIUM — timeout `wait_for(call_next)` cancellation hole, 120 s hold, no concurrency cap. Fix: handle CancelledError + semaphore/503.
8. MEDIUM — duplicated `API_DISCLAIMER` (`dependencies.py:22`, `main.py:216`); `HealthPayload` omits `integrity` (`main.py:228-233,293`).
9. LOW — `basicConfig` at import; `T/tau` no range check (`T=0` → ZeroDivision 500). Fix: `T>0`, taus in [0,1].
10. LOW — batch enrichment duplication (`classification.py:71-83,126-144`); double `st.divider()` (`app.py:404-405`); top-level `from dependencies` fragile (needs `--app-dir`/PYTHONPATH).

## Hygiene disposition

- `.playwright-mcp/` → gitignore (timestamped run-state).
- `.opencode/` → split: commit `skills/bt-*/SKILL.md` + `opencode.json` if project config; ignore vendored `plugins/graphify.js` + run artifacts; relocate `skills/tests/test_bt_acceptance.py`.
- `AGENTS.md` → commit.
- Neither tool dir currently gitignored (verified `check-ignore` RC=1).

## Fix order

Bounded reads + Content-Length cap → label allowlist → headers outermost → error logging → `get_service()` → lifespan auth → timeout/concurrency → remainder.
