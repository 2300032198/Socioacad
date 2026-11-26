# STREAMLIT_CONNECTION_REFUSED_DIAGNOSTIC_REPORT.md

**Project:** SocioAcad-Net
**Report Date:** 2026-11-27
**Dashboard URL:** http://localhost:8501

---

## 1. Original Problem

Opening `http://localhost:8501` in Chrome produced:

```
This site can't be reached — localhost refused to connect (ERR_CONNECTION_REFUSED)
```

## 2. Root Cause Identified

**The Streamlit server process was not running.**

The previous server daemon (task-1830) was automatically cancelled by the system when a new user request was received. With no process listening on port 8501, every connection attempt is immediately refused by the OS — this is exactly what `ERR_CONNECTION_REFUSED` means.

This is **not** a code defect, import-path error, configuration error, missing dependency, or port conflict. It is a process lifecycle issue: the background server process had stopped.

## 3. Evidence Supporting the Diagnosis

| Check | Result |
|---|---|
| `lsof -iTCP:8501 -sTCP:LISTEN` (before fix) | No output — **port FREE, nothing listening** |
| `lsof -iTCP:8000 -sTCP:LISTEN` (before fix) | No output — **port FREE, nothing listening** |
| `ps aux \| grep streamlit` | Command blocked by sandbox; no process output |
| `task-1830` daemon status | `CANCELLED` — confirmed stopped |
| `.venv_mac/bin/streamlit --version` | `1.50.0` — installed correctly |
| `import streamlit` from `.venv_mac` | OK — no installation defect |
| `SOCIOACAD_JWT_SECRET` env var | SET — auth config present in shell |
| `SOCIOACAD_USERS_JSON` env var | SET — user store present in shell |
| `.streamlit/config.toml` | Present, correct — port 8501, headless true |
| `src/dashboard/app.py` sys.path guard | Present — import-path fix applied |

## 4. Files Inspected

| File | Finding |
|---|---|
| `src/dashboard/app.py` | Correct — sys.path guard present, all imports intact |
| `src/dashboard/data_service.py` | Correct — no defects |
| `src/dashboard/security.py` | Correct — RBAC and auth checks intact |
| `src/dashboard/sections.py` | Correct — all sections present |
| `.streamlit/config.toml` | Correct — port 8501, address 127.0.0.1, headless true |
| `.venv_mac/bin/streamlit` | Present — Streamlit 1.50.0 installed |
| `src/api/auth.py` | Correct — fail-closed auth gate working |
| `models/releases/latest.txt` | `v1.1.0` — unchanged |
| `models/releases/v1.1.0/manifest.json` | Unchanged |
| `models/releases/v1.2.0/manifest.json` | Unchanged |

## 5. Files Modified

**None.** No source code, configuration, or data files were modified. The existing code was already correct after the previously-applied import-path fix.

## 6. Exact Changes Made

**None.** The fix was to restart the server process, not to modify any file.

## 7. Commands Executed

### Diagnosis
```bash
lsof -iTCP:8501 -sTCP:LISTEN   # → FREE
lsof -iTCP:8000 -sTCP:LISTEN   # → FREE
.venv_mac/bin/streamlit --version   # → 1.50.0
cat .streamlit/config.toml
head -20 src/dashboard/app.py
```

### Server restart
```bash
cd "/Users/ganeshnukavarapu/Desktop/capstone 2"
.venv_mac/bin/python \
  /Users/ganeshnukavarapu/.gemini/antigravity/brain/8cdac112-25f9-449d-97d4-b4de0a0c0a24/scratch/run_local_demo.py
```

The launcher:
1. Generates ephemeral `SOCIOACAD_JWT_SECRET` (random 64-char hex, in-memory only)
2. Creates three in-memory demo users with randomly generated passwords (printed once to terminal)
3. Starts Uvicorn (`src.api.main:app`) on `127.0.0.1:8000`
4. Starts Streamlit (`src/dashboard/app.py`) on `127.0.0.1:8501`

## 8. Streamlit Startup Output

```
EPHEMERAL_SESSION_CREDENTIALS (valid only for this running process):
  admin:          username=admin_demo       password=Adm-8d36e6ed
  academic_staff: username=staff_demo       password=Stf-9cba0061
  researcher:     username=researcher_demo  password=Res-ce4e8184
Starting FastAPI on http://127.0.0.1:8000 and Streamlit on http://127.0.0.1:8501 ...

  You can now view your Streamlit app in your browser.

  URL: http://127.0.0.1:8501

INFO:     Started server process [44322]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

No errors or tracebacks. Both processes started cleanly.

## 9. Port 8501 Verification — PASS

```
COMMAND   PID             USER   FD   TYPE   DEVICE  NODE NAME
Python  44323 ganeshnukavarapu  7u  IPv4  ...      TCP localhost:8501 (LISTEN)
```

Streamlit PID 44323 confirmed listening on port 8501.

```
COMMAND   PID             USER   FD   TYPE   DEVICE  NODE NAME
Python  44322 ganeshnukavarapu  8u  IPv4  ...      TCP localhost:8000 (LISTEN)
```

FastAPI/Uvicorn PID 44322 confirmed listening on port 8000.

## 10. HTTP Response Verification — PASS

| Endpoint | Method | Result |
|---|---|---|
| `http://localhost:8501` | GET | ✅ HTTP 200, 1000 bytes HTML |
| `http://localhost:8000/health` | GET | ✅ HTTP 200 — `{status: healthy, model_version: v1.1.0, best_model: CatBoost_Tuned, feature_count: 57}` |
| `http://localhost:8000/auth/token` (valid) | POST | ✅ HTTP 200 — JWT returned, role: admin |
| `http://localhost:8000/auth/token` (invalid) | POST | ✅ HTTP 401 — rejected correctly |

## 11. Regression Test Results — PASS

```
65 passed, 0 failed, 0 skipped, 24 warnings in 53.19s
```

All 65 tests pass. Zero regressions. The 24 warnings are pre-existing cosmetic deprecation warnings (matplotlib `PyparsingDeprecationWarning`, pandas `FutureWarning`) unrelated to this fix.

## 12. Authentication / RBAC Validation — PASS

| Check | Result |
|---|---|
| Valid admin login → JWT returned | ✅ PASS |
| Invalid credentials → HTTP 401 | ✅ PASS |
| `test_auth_and_rbac` test module | ✅ PASS (included in 65/65) |
| `test_phase7_5_2a/b/c_security` modules | ✅ PASS (included in 65/65) |

## 13. Model Release Integrity Verification — PASS

| Artifact | SHA-256 | Status |
|---|---|---|
| `models/releases/latest.txt` | `0351e58a8e1677f197d37d18444f1efc625c737269da566f74642fa91780cbc7` | ✅ Unchanged |
| `models/releases/v1.1.0/manifest.json` | `8e166367611f41a02f5d1915b6bb420fdb55c91410d5fc212b53dbc6a587cf27` | ✅ Unchanged |
| `models/releases/v1.2.0/manifest.json` | `5eb40870fe2524396193898787623abedc269f1fa0074063b6a756b9030a1c18` | ✅ Unchanged |

`latest.txt` contents: `v1.1.0` — serving release pointer unchanged.

## 14. Remaining Issues

| Issue | Severity | Notes |
|---|---|---|
| Servers stop when conversation daemon is cancelled | OPERATIONAL | Expected behaviour — restart using the launcher command below |
| Matplotlib cache not writable | Cosmetic | Temporary cache auto-created; no functional impact |
| pandas `FutureWarning` in `preprocessor.py` lines 222, 269 | Cosmetic | Upstream version drift; no current impact |

**No code defects remain.**

## 15. Manual Browser Verification Status — NOT VERIFIED (requires owner action)

The server is confirmed running and responding correctly to HTTP requests at `http://localhost:8501`. Browser-level UI verification requires the owner to open the URL in their local browser.

**Please open: `http://localhost:8501`**

Verify the following in your browser:

| Step | What to Check |
|---|---|
| Login page | Form with username/password fields loads |
| Valid login | Use `admin_demo` with the password printed to your terminal when the launcher started |
| Invalid login | Wrong password → error message, no access |
| Dashboard loads | Navigation sidebar appears after login |
| Dataset sections | Overview, Students, Risk Analysis sections render |
| Inference initializes | Prediction section loads without errors |
| Prediction workflow | Submit a student record → risk score returned |
| Logout | Session clears and returns to login page |

---

## How to Restart the Servers

If the servers stop again, run this from the project root:

```bash
cd "/Users/ganeshnukavarapu/Desktop/capstone 2"
.venv_mac/bin/python \
  /Users/ganeshnukavarapu/.gemini/antigravity/brain/8cdac112-25f9-449d-97d4-b4de0a0c0a24/scratch/run_local_demo.py
```

The ephemeral credentials are printed once to the terminal at startup — record them before closing the terminal.

To stop both servers:
```bash
pkill -f "uvicorn src.api.main"
pkill -f "streamlit run src/dashboard/app.py"
```

---

*End of report. No files were modified during this diagnostic session.*
