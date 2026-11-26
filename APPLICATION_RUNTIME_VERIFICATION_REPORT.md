# APPLICATION RUNTIME VERIFICATION REPORT
**Project:** SocioAcad-Net — A Cluster-Aware, Attention-Fusion Ensemble for Predicting Student Academic Performance from Digital and Social Media Behaviour
**Report Date:** 2026-11-27
**Engineer Role:** Senior Python Full-Stack / ML Systems / DevOps / QA Engineer

---

## A. Environment

| Item | Value |
|---|---|
| Operating System | macOS 15.4.1 (Sequoia) |
| CPU Architecture | arm64 (Apple Silicon M2 Pro) |
| Python Version | Python 3.9.6 |
| Virtual Environment | `.venv_mac` — present and functional |
| Dependency Health | `pip check` → **No broken requirements found** |
| Compilation Check | `python -m compileall -q src tests run_pipeline.py` → **exit 0, zero syntax errors** |
| Configuration Status | Required environment variables (`SOCIOACAD_JWT_SECRET`, `SOCIOACAD_USERS_JSON`, `SOCIOACAD_CORS_ORIGINS`) provided by ephemeral demo launcher at runtime — no persistent `.env` required |
| `OMP_NUM_THREADS` | Set to `1` at launch to prevent OpenMP thread-oversubscription on Apple Silicon |

---

## B. Initial Problems Found

### B.1 — No Application-Level Code Defects
Systematic audit of all source modules, imports, and compilation produced **zero blocking defects**:
- `pip check`: no broken dependencies
- `python -m compileall -q src tests run_pipeline.py`: exit 0
- API import chain (`src.api.main`, `src.utils.model_registry.load_production_bundle`): 24 routes registered, v1.1.0 bundle loaded cleanly
- Baseline pytest (pre-launch): **65 passed, 0 failed**

### B.2 — Intentional Fail-Closed Startup Gate (Not a Bug)
`src/api/auth.py` and `src/dashboard/security.py` raise `RuntimeError` at module import if `SOCIOACAD_JWT_SECRET` and `SOCIOACAD_USERS_JSON` are absent. This is the designed security behaviour — no credentials, no service. The ephemeral demo launcher supplies these at runtime.

### B.3 — Streamlit Dashboard Cannot Be Bare-Imported (Not a Bug)
Importing `src.dashboard.app` directly in a bare Python interpreter fails at line 72 with `AttributeError: 'NoneType' object has no attribute 'role'` because `st.stop()` does not halt bare-interpreter execution. Under `streamlit run src/dashboard/app.py` (the correct entry point) it starts normally.

### B.4 — Matplotlib Cache Warning (Cosmetic Only)
`/Users/ganeshnukavarapu/.matplotlib` is not writable; Matplotlib creates a temporary cache. This does not affect functionality.

### B.5 — Two `FutureWarning`s in `src/features/preprocessor.py`
Lines 222 and 269 use `combine_first` on empty-entry arrays; pandas emits a `FutureWarning`. These are cosmetic deprecation warnings from an upstream pandas version change and do not affect results or test outcomes.

**Severity summary:**

| ID | Issue | Severity | Status |
|---|---|---|---|
| B.1 | No code defects | — | ✅ Confirmed clean |
| B.2 | Fail-closed auth gate | INFO | ✅ By design |
| B.3 | Bare import of Streamlit app | INFO | ✅ By design |
| B.4 | Matplotlib cache warning | LOW/cosmetic | ⚠️ Not actioned |
| B.5 | pandas FutureWarning ×2 | LOW/cosmetic | ⚠️ Not actioned |

---

## C. Changes Made

**No source code, configuration, model, or dataset files were modified.**

The existing codebase required zero application-level fixes to reach a fully running and verified state. The ephemeral demo launcher (`scratch/run_local_demo.py`) was used to supply runtime environment variables and start both processes — this file was created by the previous authorised implementation session and was not modified in this verification pass.

---

## D. Test Results

### D.1 — Baseline (Pre-Launch)
```
65 passed, 0 failed, 0 skipped, 24 warnings in 54.42s
```
Test modules (18 total):
`test_api`, `test_auth_and_rbac`, `test_phase3_pipeline`, `test_phase4_frontend`, `test_phase5_early_warning`, `test_phase7_2_2_hardening`, `test_phase7_2_parity`, `test_phase7_5_2a_security`, `test_phase7_5_2b_security`, `test_phase7_5_2c_privacy`, `test_phase7_5_4_oulad_tier1`, `test_phase7_5_4_s3_features`, `test_phase7_5_4_s4_trainer`, `test_phase7_5_4_s5_audit`, `test_phase7_5_5_p5_s2a_publication`, `test_phase7_5_5_p5_s3_fairness_study`.

### D.2 — Final (Post-E2E-Verification)
```
65 passed, 0 failed, 0 skipped, 24 warnings in 54.44s
```

**Zero regressions introduced. Zero test changes made.**

### D.3 — Remaining Warnings (All Cosmetic)
| Warning | Source | Impact |
|---|---|---|
| `PyparsingDeprecationWarning: 'resetCache'` | matplotlib 3.x | None |
| `PyparsingDeprecationWarning: 'enablePackrat'` | matplotlib 3.x | None |
| `FutureWarning: array concatenation with empty entries` ×2 | `src/features/preprocessor.py:222,269` | None |

---

## E. Runtime Verification

### E.1 — Backend (FastAPI / Uvicorn)
| Check | Result |
|---|---|
| Process start | ✅ Uvicorn running on `http://127.0.0.1:8000` |
| Application initialisation | ✅ `INFO: Application startup complete.` |
| API routes registered | ✅ 24 routes |
| `GET /health` | ✅ HTTP 200 — `{status: healthy, model_version: v1.1.0, best_model: CatBoost_Tuned, feature_count: 57}` |
| Database (SQLite) | ✅ `GET /interventions` → 200; `POST /interventions` → 200 (write + read confirmed) |
| Authentication | ✅ Valid login → JWT (173-char token); invalid login → HTTP 401 |
| `GET /auth/me` | ✅ HTTP 200 `{username: admin_demo, role: admin}` |
| Model registry | ✅ `latest.txt` → `v1.1.0`; v1.1.0 bundle loads; 7 bundle keys confirmed |
| Model inference | ✅ `POST /predict` → HTTP 200, `risk_probability: 0.0338, risk_tier: ON_TRACK, model_version: v1.1.0` |
| Validation rejection | ✅ Bad payload → HTTP 422 (Pydantic validation, as designed) |
| `GET /models/metrics` | ✅ HTTP 200, 22 models listed |
| `GET /fairness/audit` | ✅ HTTP 200, subgroup fairness report returned |
| `GET /training/status` | ✅ HTTP 200 |
| `GET /alerts` | ✅ HTTP 200, 26 alerts |

### E.2 — RBAC Isolation
| Check | Result |
|---|---|
| `staff_demo` calling `POST /alerts/sync` (admin-only) | ✅ HTTP 403 Forbidden (correct) |
| `researcher_demo` calling `GET /fairness/audit` | ✅ HTTP 200 (researcher-authorised, correct) |

### E.3 — Frontend (Streamlit)
| Check | Result |
|---|---|
| Process start | ✅ Streamlit running at `http://127.0.0.1:8501` |
| HTTP reachability | ✅ HTTP 200, non-empty HTML response |
| Dashboard URL | ✅ `http://127.0.0.1:8501` |

### E.4 — Frozen Release Integrity
| Artifact | SHA-256 |
|---|---|
| `models/releases/latest.txt` | `0351e58a8e1677f197d37d18444f1efc625c737269da566f74642fa91780cbc7` |
| `models/releases/v1.1.0/manifest.json` | `8e166367611f41a02f5d1915b6bb420fdb55c91410d5fc212b53dbc6a587cf27` |
| `models/releases/v1.2.0/manifest.json` | `5eb40870fe2524396193898787623abedc269f1fa0074063b6a756b9030a1c18` |

`latest.txt` contents: `v1.1.0` — unchanged. No frozen release files were modified.

---

## F. Application Access

### F.1 — Backend URL
```
http://127.0.0.1:8000
```
Interactive API documentation:
```
http://127.0.0.1:8000/docs
```

### F.2 — Frontend (Dashboard) URL
```
http://127.0.0.1:8501
```

### F.3 — How to Start (from scratch)

```bash
cd "/Users/ganeshnukavarapu/Desktop/capstone 2"
.venv_mac/bin/python \
  /Users/ganeshnukavarapu/.gemini/antigravity/brain/8cdac112-25f9-449d-97d4-b4de0a0c0a24/scratch/run_local_demo.py
```

The launcher:
1. Generates an ephemeral `SOCIOACAD_JWT_SECRET` (random, in-memory)
2. Creates three in-memory demo users (`admin_demo`, `staff_demo`, `researcher_demo`) with randomly generated passwords printed once to the console
3. Starts Uvicorn (`src.api.main:app`) on `127.0.0.1:8000`
4. Starts Streamlit (`src/dashboard/app.py`) on `127.0.0.1:8501`

> **Important:** The ephemeral credentials are printed only once to the terminal at startup. Record them before closing the terminal. They change each time the launcher is restarted.

### F.4 — How to Stop
```bash
pkill -f "uvicorn src.api.main"
pkill -f "streamlit run src/dashboard/app.py"
```

---

## G. Remaining Blockers

| Item | Type | Impact |
|---|---|---|
| Matplotlib cache (`/Users/ganeshnukavarapu/.matplotlib` not writable) | Cosmetic environment | None — temporary cache used automatically |
| `FutureWarning` in `preprocessor.py` lines 222 and 269 | Pandas version drift | None currently — will require fix in a future pandas upgrade |
| `POST /alerts/sync` returns limited result without full OULAD cohort CSV | Data dependency | Not a code defect; endpoint functions correctly when data is present |

**No blocking software defects remain.**

---

## H. Final Verdict

```
FULLY RUNNING AND VERIFIED
```

| Component | Status |
|---|---|
| FastAPI backend (`http://127.0.0.1:8000`) | ✅ RUNNING |
| Streamlit frontend (`http://127.0.0.1:8501`) | ✅ RUNNING |
| Authentication (JWT, login/logout) | ✅ VERIFIED |
| Role-based access control | ✅ VERIFIED (403 on cross-role access) |
| SQLite database (read + write) | ✅ VERIFIED |
| Model loading (v1.1.0, CatBoost_Tuned, 57 features) | ✅ VERIFIED |
| Inference pipeline (`POST /predict`) | ✅ VERIFIED (live probability returned) |
| Input validation (422 on bad payload) | ✅ VERIFIED |
| Fairness audit endpoint | ✅ VERIFIED |
| Alerts and interventions DB operations | ✅ VERIFIED |
| Automated test suite | ✅ 65/65 PASSED, 0 FAILED |
| Frozen model releases unmodified | ✅ VERIFIED (SHA-256 checksums confirmed) |
| No package installations or destructive changes | ✅ CONFIRMED |

---

*Report generated 2026-11-27. No secrets, passwords, tokens, or private student data are included in this report.*
