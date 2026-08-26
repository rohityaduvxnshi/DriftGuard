# DEPLOYMENT — running DriftGuard locally

The practical "get it running" guide. Related docs:
[../README.md](../README.md) (overview), [../HANDOVER.md](../HANDOVER.md) (read first
if you just inherited this), [API.md](API.md) (endpoint reference),
[RUNBOOK.md](RUNBOOK.md) (retrain / promote / drift tasks),
[UNDERSTANDING.md](UNDERSTANDING.md) (how the code works),
[GLOSSARY.md](GLOSSARY.md) (terms).

---

## What "deployment" means here

DriftGuard runs on your own machine and answers on `http://127.0.0.1:8000`. There
is no hosted instance and nothing in this repo talks to a third party. Cloud
hosting — a managed container host, a reverse proxy, a custom domain, a keep-alive
cron — was removed during the handover. Nothing requires an account, an API key, a
token, or an environment variable: the dataset, the trained model and the drift
report are all committed to git, so a fresh clone runs offline.

---

## Prerequisites

| Requirement | Why | How to check |
|---|---|---|
| **Python 3.12** (required, not a preference) | Every dependency is pinned against 3.12; developed on 3.12.10 | `py -3.12 --version` (Windows) / `python3.12 --version` |
| **git** | To clone the repo | `git --version` |
| **Docker Desktop** (optional) | Only needed for Path B | `docker --version` |

`requirements.txt` pins exact versions (numpy 2.5.0, pandas 2.3.3, scikit-learn
1.9.0, xgboost 3.3.0, mlflow 3.14.0, evidently 0.7.21, fastapi 0.139.0, uvicorn
0.49.0, pydantic 2.13.4, requests 2.34.2, ruff 0.15.20, pytest 9.1.1, httpx
0.28.1). On a different Python minor version pip will usually fail to find a
matching wheel — see [Troubleshooting](#troubleshooting).

**Network:** needed once, for `pip install` (or `docker build`). After that you can
work fully offline. `data/raw/hour.csv` (the UCI dataset, 17,379 rows, 1.1 MB),
`models/model.json`, `models/reference.csv`, `reports/drift_report.html` and
`reports/drift_summary.json` are all committed.

---

## Path A — virtualenv (the normal development path)

Run every command **from the repo root**.

### Windows (PowerShell)

```powershell
git clone https://github.com/rohityaduvxnshi/DriftGuard.git
cd DriftGuard

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe -m pytest -q                       # expect: 19 passed
.\.venv\Scripts\python.exe -m ruff check .                    # expect: All checks passed!
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```

### macOS / Linux

```bash
git clone https://github.com/rohityaduvxnshi/DriftGuard.git
cd DriftGuard

python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python -m pytest -q                                 # expect: 19 passed
.venv/bin/python -m ruff check .                              # expect: All checks passed!
.venv/bin/python -m uvicorn src.app:app --port 8000
```

Calling the venv interpreter by path (`.\.venv\Scripts\python.exe`) instead of
activating the venv is deliberate — it removes a whole class of "which Python am I
in?" mistakes. Activating (`.\.venv\Scripts\Activate.ps1` / `source
.venv/bin/activate`) and then using plain `python` works exactly the same.

`--reload` is fine while editing (`uvicorn src.app:app --port 8000 --reload`) but
restarts the server on every file save; plain `--port 8000` is the normal way to
run it.

### Verify it started

The startup log line you want to see is `model loaded from ...\models\model.json
(17 features)`, followed by uvicorn's `Uvicorn running on http://127.0.0.1:8000`.

**Health check** — PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

macOS / Linux:

```bash
curl -s http://127.0.0.1:8000/health
```

Expected body:

```json
{"status":"ok","model_loaded":true,"model_name":"driftguard-demand","n_features":17}
```

**A real prediction** — PowerShell:

```powershell
$body = @'
{"season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,
 "weathersit":1,"temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,
 "lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}
'@
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
  -ContentType application/json -Body $body
```

macOS / Linux:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,
       "weathersit":1,"temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,
       "lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}'
```

That payload is a 5pm working-day hour, warm, good weather. Expected shape:

```json
{"predicted_cnt": 420.19, "model_name": "driftguard-demand", "latency_ms": 1.9}
```

`predicted_cnt` lands roughly in the **420–485** range depending on the model
build; `latency_ms` varies per machine. All 17 fields are required — see
[API.md](API.md) for the full field reference and the 422 validation rules.

---

## Path B — Docker

```powershell
docker compose up --build      # http://localhost:8000
```

or without compose:

```powershell
docker build -t driftguard .
docker run --rm -p 8000:8000 driftguard
```

Both command sets are identical on macOS/Linux.

### What is in the image (and what is not)

`Dockerfile` starts from `python:3.12-slim`, installs `requirements-serve.txt`,
copies `src/`, and **bakes in** three artifacts so the service needs no external
store:

- `models/model.json` — the trained model
- `reports/drift_report.html` — served at `/drift-report`
- `reports/drift_summary.json` — served at `/drift`

Deliberately excluded (see `.dockerignore` and `requirements-serve.txt`):

- **mlflow and evidently** — training and drift computation are offline jobs. The
  serving path is `app -> load_model (XGBoost) + FastAPI`, and `GET /drift` only
  reads the pre-computed JSON, so neither library is ever imported at serve time.
- **the dataset** (`data/`), **`models/reference.csv`**, `mlruns/`, `mlflow.db` —
  drift *computation* inputs, not serving inputs.
- **`tests/`, `conftest.py`, `docs/`, `.github/`, `requirements.txt`** — not part
  of the running service.

The container runs as a non-root user (`appuser`).

**Measured image size: 740 MB.** The first build was 1.73 GB: the regular xgboost
manylinux wheel pulls in ~400 MB of nvidia/nccl CUDA libraries that a CPU-only
container can never use. `requirements-serve.txt` therefore pins
`xgboost-cpu==3.3.0`, the official CPU-only build of the same package —
`import xgboost` is unchanged and predictions are identical. Training and
development keep the regular wheel in `requirements.txt`.

### Health status

The image declares a `HEALTHCHECK` that calls `/health` with the Python standard
library (no curl in the image):

```
--interval=30s --timeout=3s --start-period=25s --retries=3
```

Read it with:

```powershell
docker ps
```

The `STATUS` column shows `Up 10 seconds (health: starting)` during the 25 s start
period, then `Up 2 minutes (healthy)`, or `(unhealthy)` after 3 consecutive failed
probes. For just the status string:

```powershell
docker inspect --format "{{.State.Health.Status}}" <container-id>
```

---

## Changing the port

Three places matter, depending on how you run it.

**Virtualenv:** pass the flag.

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 9000
```

**`docker run`:** the Dockerfile's `CMD` is
`sh -c "uvicorn src.app:app --host 0.0.0.0 --port ${PORT:-8000}"`, so `PORT`
overrides the in-container port. Map the same number on the host:

```powershell
docker run --rm -e PORT=9000 -p 9000:9000 driftguard
```

If you only want a different *host* port and leave the container on 8000, don't
set `PORT` at all — just remap: `docker run --rm -p 9000:8000 driftguard`.

**docker-compose:** edit `docker-compose.yml`:

```yaml
    ports:
      - "9000:9000"
    environment:
      - PORT=9000
```

One caveat, worth knowing before you change `PORT`: the `HEALTHCHECK` line in the
`Dockerfile` hard-codes `http://127.0.0.1:8000/health`. If you move the container's
internal port off 8000 the health probe will fail and the container will report
`unhealthy` even though it serves fine. Either edit that URL in the Dockerfile too,
or use the host-side remap (`-p 9000:8000`) and leave the container on 8000.

---

## Verifying a deployment

With the service running, five checks cover everything:

| Check | Expected |
|---|---|
| `GET /health` | 200, `{"status":"ok","model_loaded":true,"model_name":"driftguard-demand","n_features":17}` |
| `POST /predict` (payload above) | 200, `predicted_cnt` roughly 420–485, plus `model_name` and `latency_ms` |
| `GET /drift` | 200, the committed summary: `drift_share` 0.7222…, `dataset_drift` true, `n_drifted_columns` 13, `n_columns` 18, `threshold` 0.5, `report_url` `/drift-report` |
| `GET /drift-report` | 200, the Evidently HTML report (4.5 MB — it takes a moment to render) |
| `GET /docs` | 200, FastAPI's interactive Swagger UI; "Try it out" on `/predict` is pre-filled with the example payload |

Every response also carries an `X-Process-Time-ms` header, and the server logs one
line per request: `request method=... path=... status=... latency_ms=...`.

The committed `/drift` numbers describe the **simulated-drift** batch — drift here
is engineered, not natural, because the dataset is historical (2011–2012) with no
live stream. See [UNDERSTANDING.md](UNDERSTANDING.md) and [RUNBOOK.md](RUNBOOK.md).

---

## Regenerating the baked artifacts

You need this when you retrain, change features, or change the drift simulation.

```powershell
.\.venv\Scripts\python.exe -m src.train              # -> models/model.json, mlflow.db, mlruns/
.\.venv\Scripts\python.exe -m src.drift              # -> models/reference.csv (rebuild after retraining)
.\.venv\Scripts\python.exe -m scripts.simulate_drift # -> reports/drift_report.html + drift_summary.json
```

macOS / Linux: same commands with `.venv/bin/python`.

Order matters. `models/reference.csv` is the training feature distribution **plus
the served model's predictions on it**, so after `-m src.train` writes a new
`model.json` the old reference belongs to the old model — rebuild it before
regenerating the report. `-m src.train` also exits non-zero if the new model fails
to beat the best seasonal-naive baseline (test RMSE 107.22), which is a deliberate
guard, not a bug.

**Then rebuild the image.** `model.json`, `drift_report.html` and
`drift_summary.json` are `COPY`d at build time, so a running or previously built
container keeps serving the old ones until you rebuild:

```powershell
docker compose up --build
```

Retraining is a decision, not a chore — read [RUNBOOK.md](RUNBOOK.md) before you
run `-m src.retrain` or `promote()`. Nothing is auto-promoted.

---

## MLflow UI (optional, local)

Training logs params, metrics and the model to a local SQLite backend. To browse
runs:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

macOS / Linux:

```bash
.venv/bin/python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000`. Experiment `driftguard`, registered model
`driftguard-demand`.

**A fresh clone has no `mlflow.db` and no `mlruns/`** — both are gitignored and are
created by your first `python -m src.train`. Starting the UI before then gives you
an empty (or missing-database) view; that is expected, not a broken install. The
test suite never touches the real `mlflow.db`: the tests monkeypatch `TRACKING_URI`
to a pytest `tmp_path`, which is why 19 tests pass on a clean clone.

MLflow is in `requirements.txt` only — it is not in the Docker image.

---

## Continuous integration

`.github/workflows/ci.yml` is the only workflow. It runs on **push to `main`** and
on **every pull request**, on `ubuntu-latest`, sequentially — any failing step
blocks the rest:

1. `actions/checkout@v4`
2. `actions/setup-python@v5` with Python 3.12 and pip caching
3. `pip install -r requirements.txt`
4. `ruff check .`
5. `python scripts/download_data.py` — **now a no-op**: `hour.csv` is committed, so
   the script prints "already present — skipping download" and exits 0. Kept as a
   fallback for anyone starting from an empty `data/raw/`.
6. `pytest -q` — the same 19 tests you run locally
7. training smoke test: `train(save=False, register=False, n_estimators=30)` on the
   real data, asserting a positive RMSE
8. `docker build -t driftguard:ci .` — proves the serving image still builds

**CI needs no secrets**, because the project has none. The pipeline has been
genuinely red once (a non-hermetic test that depended on a local `mlflow.db`) and
green after the fix, so "red blocks the merge" is verified rather than assumed.

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Running from the wrong directory, or not as a module | `cd` to the repo root and use `python -m src.train`, `python -m scripts.simulate_drift`, `python -m uvicorn src.app:app` |
| Same error, but only under `python src/train.py` | Script mode puts `src/` on `sys.path`, not the repo root, so `from src import data` fails | Always `python -m src.train` (module mode). Same for `src.retrain`, `src.drift`, `scripts.simulate_drift` |
| `pytest` can't import `src` | — | It can: the empty `conftest.py` at the repo root is what puts the root on `sys.path`. Don't delete it |
| `pip install` fails resolving wheels | Interpreter is not 3.12 | `python --version`; recreate the venv with `py -3.12 -m venv .venv` / `python3.12 -m venv .venv` |
| `OSError: [Errno 2] No such file or directory: '...\statsmodels\tsa\vector_ar\tests\JMulTi_results\...'` during `pip install`, on Windows | Windows' 260-character path limit. `statsmodels` (pulled in by `evidently`) ships deeply nested test fixtures with very long filenames, and the venv sits at a path deep enough to push them over | Clone to a shorter path (`C:\dev\DriftGuard` rather than a deep `Documents\...\Temp\...` tree), or enable Windows long-path support. See below |
| `[Errno 10048] ... address already in use` on 8000 | Another process (often an old uvicorn) holds the port | See the commands below |
| `docker: command not found` / `error during connect` | Docker not installed, or Docker Desktop not running | Install/start Docker Desktop, wait for "Engine running", retry. Or skip Docker entirely — Path A is the full service |
| `FileNotFoundError: models/model.json` | The model file is missing or you're not at the repo root | It is committed — `git status models/model.json`, restore with `git checkout -- models/model.json`, or retrain with `python -m src.train` |
| `GET /drift-report` returns 404 | `reports/drift_report.html` doesn't exist at that path | Regenerate: `python -m scripts.simulate_drift`. In Docker, rebuild the image |
| `GET /drift` returns `{"status":"no_report", ...}` | `reports/drift_summary.json` missing (never a 404 — the endpoint always answers 200) | Same fix: `python -m scripts.simulate_drift` |
| `pytest` takes a while | Two tests train real XGBoost models | Expected; see below |
| `mlflow.exceptions.RestException: Registered Model 'driftguard-demand' not found` | The registry lives in the gitignored `mlflow.db`, which a fresh clone does not have | Run `python -m src.train` once to create it, or work against a throwaway registry as the tests do |
| Container reports `unhealthy` but `/health` works | `PORT` was changed; the `HEALTHCHECK` URL is hard-coded to 8000 | Edit the Dockerfile's HEALTHCHECK, or keep the container on 8000 and remap on the host |

### Port 8000 already in use

Windows (PowerShell) — find the PID in the last column, then kill it:

```powershell
netstat -ano | findstr :8000
taskkill /PID <pid> /F
```

macOS / Linux:

```bash
lsof -i :8000
kill -9 <pid>
```

If the holder is something you want to keep, run DriftGuard elsewhere instead —
see [Changing the port](#changing-the-port).

### Windows long-path failures during `pip install`

This one is confirmed reproducible, and it is worth knowing about before you spend
an hour on it. `evidently` pulls in `statsmodels`, which ships test fixtures with
names like:

```
Lib\site-packages\statsmodels\tsa\vector_ar\tests\JMulTi_results\
macrodata_jmulti_c_granger_causality_realcons_realgdp.txt
```

That relative path alone is ~120 characters. On a Windows system without long-path
support enabled, if your project directory is already deep, the total exceeds 260
characters and pip fails partway through with `OSError: [Errno 2] No such file or
directory` — pointing at a file it is trying to *create*, which reads as nonsense
until you know the cause. pip prints a hint about long paths at the end.

Two fixes, either works:

1. **Clone somewhere shallow.** `C:\dev\DriftGuard` leaves plenty of headroom. A
   normal location like `C:\Users\<you>\Documents\GitHub\DriftGuard` is also fine —
   this was only hit at an unusually deep temp path.
2. **Enable long-path support** (needs admin, one time):

```powershell
New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' `
  -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

Then delete the half-installed `.venv` and start over — a partial install leaves the
environment in a state pip will not repair on its own.

This affects **installation only**. Nothing in DriftGuard itself creates long paths.

### "Why is pytest slow?"

`tests/test_train.py::test_smoke_train_produces_model_beating_naive` trains a real
40-tree model, and `tests/test_retrain.py::test_drift_triggers_candidate_without_promoting`
runs the full drift → candidate-training path (Evidently plus an XGBoost fit). They
are slow on purpose: they are the tests that prove the pipeline actually works
end to end, not just that the functions are callable. Expect **19 passed**. To
iterate faster on one area, scope the run: `python -m pytest tests/test_api.py -q`.

### "Registered Model not found", in more detail

MLflow's model registry is stored in `mlflow.db`, which is gitignored — a fresh
clone has no registry at all. Anything that reads a registry version (for example
`promote("1")`) will fail until you have trained at least once locally. This is
exactly the bug that turned CI red the first time it ran; the fix was to make the
test register the served model into a per-test throwaway registry. If you write new
registry-touching tests, follow the same pattern (`monkeypatch.setattr(retrain,
"TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")`) so the suite
stays hermetic.
