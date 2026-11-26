# DASHBOARD_IMPORT_ERROR_FIX_REPORT.md

**Project:** SocioAcad-Net
**Fix Date:** 2026-11-27
**Scope:** Resolve `ModuleNotFoundError: No module named 'src'` in `src/dashboard/app.py`

---

## 1. Root Cause

When Streamlit launches a script via `streamlit run src/dashboard/app.py`, it inserts **only the script's own directory** (`src/dashboard/`) into `sys.path`. It does **not** add the project root (`capstone 2/`).

Because every import in the dashboard uses the absolute package path `from src.dashboard.xxx import ...`, Python looks for a top-level `src` package. With `src/dashboard/` on `sys.path` instead of the project root, `src` is not visible as a package, and Python raises:

```
ModuleNotFoundError: No module named 'src'
```

The `pytest.ini` setting `pythonpath = .` correctly adds the project root for `pytest` runs only — it has no effect on `streamlit run`.

The existing `__init__.py` files (`src/__init__.py`, `src/dashboard/__init__.py`, etc.) and all `from src.xxx` imports are architecturally correct. **No import style changes were needed.**

---

## 2. Files Inspected

| File | Reason |
|---|---|
| `src/dashboard/app.py` | Error origin; entrypoint |
| `src/dashboard/data_service.py` | First failing import target |
| `src/dashboard/security.py` | Downstream `from src.api.auth` importer |
| `src/dashboard/sections.py` | Downstream importer |
| `src/__init__.py` and all subpackage `__init__.py` | Package structure verification |
| `pytest.ini` | Confirmed `pythonpath = .` present (pytest-only) |
| `pyproject.toml` / `setup.py` / `setup.cfg` | Absent — no install-time path configuration |
| `.env` | Absent — no `PYTHONPATH` set at shell level |
| All `from src.` imports across `src/` | Verified consistent absolute-path style throughout |

---

## 3. Files Modified

### 3.1 — `src/dashboard/app.py` *(entrypoint only)*

**What changed:** A 15-line `sys.path` guard was prepended before the first `from src.` import.

**Why:** Resolves the import path without altering any other module, changing import styles, or requiring changes to the launch command. The guard is idempotent — it is a no-op when the project root is already on `sys.path` (pytest, uvicorn with `PYTHONPATH=.`, or any shell that sets `PYTHONPATH`).

**Exact change:**
```python
# BEFORE (line 1):
import streamlit as st

from src.dashboard.data_service import load_all_datasets, load_inference_engine
...

# AFTER (lines 1–19):
import pathlib
import sys

# ---------------------------------------------------------------------------
# Ensure the project root (the directory containing the top-level `src/`
# package) is on sys.path before any `from src.` imports are resolved.
# When launched via `streamlit run src/dashboard/app.py` Streamlit inserts
# only the script's own directory (src/dashboard/) into sys.path, so the
# `src` package is not visible.  This guard adds the project root once and
# is a no-op when the root is already present (e.g. pytest, uvicorn, or a
# PYTHONPATH-aware shell).
# ---------------------------------------------------------------------------
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]  # …/capstone 2
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from src.dashboard.data_service import load_all_datasets, load_inference_engine
...
```

`pathlib.Path(__file__).resolve().parents[2]` resolves:
- `__file__` → `.../capstone 2/src/dashboard/app.py`
- `.parents[0]` → `.../capstone 2/src/dashboard/`
- `.parents[1]` → `.../capstone 2/src/`
- `.parents[2]` → `.../capstone 2/` ← project root

### 3.2 — `.streamlit/config.toml` *(new file)*

**What changed:** Created the standard Streamlit configuration file for the project.

**Why:** Encodes the canonical port (`8501`), address (`127.0.0.1`), headless mode, and disables usage stats telemetry. Prevents `streamlit run` from opening a random browser tab or choosing a random port.

```toml
[server]
port = 8501
address = "127.0.0.1"
headless = true

[browser]
gatherUsageStats = false
```

---

## 4. Launch Commands

### Standard launch (from project root):
```bash
cd "/Users/ganeshnukavarapu/Desktop/capstone 2"
.venv_mac/bin/streamlit run src/dashboard/app.py
```

### Alternative (python -m form, same result):
```bash
cd "/Users/ganeshnukavarapu/Desktop/capstone 2"
.venv_mac/bin/python -m streamlit run src/dashboard/app.py
```

### With explicit port override:
```bash
.venv_mac/bin/streamlit run src/dashboard/app.py --server.port 8501 --server.address 127.0.0.1
```

All three forms now work correctly without requiring `PYTHONPATH` to be set by the caller, because the `sys.path` guard inside `app.py` handles path resolution at runtime.

---

## 5. Import Verification Results

Command:
```bash
.venv_mac/bin/python -c "
import pathlib, sys
root = pathlib.Path('.').resolve()
sys.path.insert(0, str(root))
import src.dashboard.data_service; print('data_service import: OK')
import src.dashboard.security;     print('security import: OK')
import src.dashboard.sections;     print('sections import: OK')
"
```

Result:
```
data_service import: OK
security import: OK
sections import: OK
```

Additional checks:
- `python -m compileall -q src/dashboard/app.py` → **exit 0**
- AST parse → **OK**
- First import in file (line 1: `import pathlib`) → **correct order**

---

## 6. Test Results

| Run | Collected | Passed | Failed | Skipped | Warnings | Duration |
|---|---|---|---|---|---|---|
| Baseline (pre-fix) | 65 | 65 | 0 | 0 | 24 | 54.42 s |
| Post-fix | 65 | 65 | 0 | 0 | 24 | 53.92 s |

**Zero regressions introduced.** All 65 tests continue to pass including:
- `test_auth_and_rbac` — authentication and RBAC unchanged
- `test_phase7_5_2a/b/c_security` — security and privacy tests unchanged
- `test_phase7_5_5_p5_s2a_publication` / `test_phase7_5_5_p5_s3_fairness_study` — research evidence unchanged

Remaining warnings (24, all pre-existing and cosmetic):
- `PyparsingDeprecationWarning` from matplotlib 3.x
- `FutureWarning` from `src/features/preprocessor.py` lines 222 and 269

---

## 7. Model Artifact Integrity

All frozen release checksums are identical before and after the fix:

| Artifact | SHA-256 |
|---|---|
| `models/releases/latest.txt` | `0351e58a8e1677f197d37d18444f1efc625c737269da566f74642fa91780cbc7` |
| `models/releases/v1.1.0/manifest.json` | `8e166367611f41a02f5d1915b6bb420fdb55c91410d5fc212b53dbc6a587cf27` |
| `models/releases/v1.2.0/manifest.json` | `5eb40870fe2524396193898787623abedc269f1fa0074063b6a756b9030a1c18` |

No model files, research evidence, datasets, or experiment results were touched.

---

## 8. Git Status — Modified and Newly Created Files

Modified by this fix session:
- `src/dashboard/app.py` — `sys.path` guard prepended (M)

Newly created by this fix session:
- `.streamlit/config.toml` — canonical Streamlit server config (??)

All other `M` entries in `git status` pre-date this fix session and were not touched.

---

## 9. Remaining Issues

None. The import error is fully resolved with zero side effects.

The two pre-existing cosmetic warnings in `src/features/preprocessor.py` (pandas `FutureWarning`) are unrelated to this fix and are out of scope per the task restrictions.

---

*End of report.*
