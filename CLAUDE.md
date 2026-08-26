# CLAUDE.md — DriftGuard context & changelog

> **Instruction to self:** Read this file at the start of every session. Update
> **Current Status** and the **Changelog** before ending any session that changed
> the project. This is the single source of truth for project state.
>
> For an exhaustive, machine-facing description of every module, contract and
> invariant, read [`docs/AI_CONTEXT.md`](docs/AI_CONTEXT.md) as well.

---

## 1. Project Overview

DriftGuard is an end-to-end demand-forecasting **service** (not a notebook) for
**UCI bike-share hourly demand**. Raw `hour.csv` → leak-free feature engineering
(calendar + weather + lags + rolling stats) → XGBoost regressor tracked in MLflow
→ FastAPI serving (`/predict`, `/predict/batch`, `/health`, `/drift`) → Evidently
drift monitoring → **gated** retraining candidate (no blind auto-deploy) → Docker
→ GitHub Actions CI → **runs locally on `http://127.0.0.1:8000`**. It exists as an
MLOps portfolio piece proving production **ownership** of a model — serving,
monitoring, and a defensible retraining story — not just training.

**The project runs entirely on localhost.** It requires no cloud account, no
credentials, no API keys, no environment variables, and no external services.

---

## 2. Architecture & Stack

Component → tool:

- **Data/features:** pandas, numpy — `src/data.py`
- **Model:** XGBoost `XGBRegressor` — `src/train.py`, saved to `models/model.json`
- **Tracking:** MLflow local — SQLite backend (`sqlite:///mlflow.db`) + `mlruns/` artifacts
- **Serving:** FastAPI + uvicorn, Pydantic v2 — `src/app.py`, `src/schemas.py`
- **Drift:** Evidently `DataDriftPreset` — `src/drift.py`, `reports/drift_report.html`
- **Retrain:** gated candidate registration — `src/retrain.py`
- **Container:** Docker (`python:3.12-slim`), `docker-compose` for local runs
- **CI:** GitHub Actions — `.github/workflows/ci.yml`
- **Runtime:** local only — uvicorn or Docker, port **8000**

### Resolved exact versions (pinned 2026-07-03, Python 3.12.10, Win11)

| Package | Version | Package | Version |
|---|---|---|---|
| numpy | 2.5.0 | mlflow | 3.14.0 |
| pandas | 2.3.3 | evidently | 0.7.21 |
| scikit-learn | 1.9.0 | fastapi | 0.139.0 |
| xgboost | 3.3.0 | uvicorn | 0.49.0 |
| pydantic | 2.13.4 | requests | 2.34.2 |
| httpx | 0.28.1 | ruff | 0.15.20 |
| pytest | 9.1.1 | | |

Direct deps pinned in `requirements.txt`; transitive deps resolve from these.
`requirements-serve.txt` is the lean serving subset (no mlflow, no evidently,
`xgboost-cpu` instead of `xgboost`).

---

## 3. Current Status

**All phases complete. The project is finished, tested, and runs locally.**

- **Phase 0 — Scaffolding: ✅ COMPLETE.** Repo skeleton, venv, pinned deps
  installed clean, Evidently API introspected, this file created.
- **Phase 1 — Data pipeline: ✅ COMPLETE.** 17,379 raw rows → 15,550 engineered
  (leak-free); 17 features; chrono split 10,885 / 2,332 / 2,333. 5 tests pass.
- **Phase 2 — Model + MLflow: ✅ COMPLETE.** XGBoost test RMSE **50.94** / MAE
  31.87 / MAPE 27.1% / R² 0.943 vs best seasonal-naive RMSE **107.22** (–52%).
  Logged to MLflow (sqlite), registered `driftguard-demand` v1, saved
  `models/model.json`. 3 tests pass.
- **Phase 3 — FastAPI serving: ✅ COMPLETE.** `/health`, `/predict`,
  `/predict/batch` with Pydantic v2 validation (422 on bad input), per-request
  latency middleware + response field. Verified on live uvicorn (5pm workday →
  ~485). 5 tests pass.
- **Phase 4 — Drift monitoring: ✅ COMPLETE.** `src/drift.py` (Evidently
  DataDriftPreset, data+prediction drift), `scripts/simulate_drift.py`,
  `models/reference.csv` (training dist + preds), `/drift` + `/drift-report`
  endpoints, `reports/drift_report.html`. In-dist share 0.000, drifted 0.722.
  `test_drift.py` (3 pass). Serving path stays Evidently-free (reads summary JSON).
- **Phase 5 — Gated retraining: ✅ COMPLETE.** `src/retrain.py`: drift →
  candidate trained on train+val window → registered as new MLflow version →
  **served model NOT changed** (`promote()` is a separate manual swap). Demo:
  candidate v2 test RMSE 46.81 vs prod 50.94; model.json byte-unchanged.
  `test_retrain.py` (3 pass, incl. hash-equality check on the served model).
- **Phase 6 — Dockerization: ✅ COMPLETE (built + verified 2026-07-13).**
  `Dockerfile` (python:3.12-slim, non-root, `requirements-serve.txt`, bakes
  model.json + drift report, uvicorn on `$PORT`, default 8000), `docker-compose.yml`,
  `requirements-serve.txt`. **Measured image size: 740 MB** (first build was
  1.73 GB — the regular xgboost manylinux wheel drags ~400 MB of nvidia/nccl CUDA
  deps; serve image now pins `xgboost-cpu`, same `import xgboost`, identical
  predictions). `docker run` verified: `/health`, `/predict` (420.19, ~5 ms
  in-container), `/drift` all OK.
- **Phase 7 — CI/CD: ✅ COMPLETE (live run green 2026-07-13).**
  `.github/workflows/ci.yml`: install → ruff → download data → pytest → training
  smoke test → `docker build` (sequential; any failure blocks). First live run was
  genuinely RED — the promote test depended on the local gitignored `mlflow.db`
  (see changelog v1.1) — which also proved red-on-failure blocking; green after
  making the test hermetic. Needs no secrets.
- **Phase 8 — Local deployment: ✅ COMPLETE (2026-08-25).** Was a cloud phase;
  reduced to localhost during the handover. Runs two ways, both on port 8000:
  a virtualenv + uvicorn, or `docker compose up --build`. See §7.
- **Phase 9 — Benchmarks + docs: ✅ COMPLETE.** `scripts/benchmark_latency.py`;
  measured latency (i5 11th-gen, single row): **model-only p50 1.64 / p95 2.57 /
  p99 3.68 ms**; **HTTP /predict p50 12.3 / p95 28.7 / p99 38.1 ms**. Honest README
  plus the full handover documentation set in `docs/`.

**2026-08-25 handover session:** project transferred to a new owner. All cloud and
VPS deployment removed (`fly.toml`, `.github/workflows/keepalive.yml`,
`projects.config.entry.json` deleted). Serving port standardised to **8000**
everywhere. `data/raw/hour.csv` committed (1.1 MB) so a fresh clone runs with zero
network access. Full documentation set authored under `docs/`. Verified: `ruff
check .` clean, `pytest -q` → **19 passed**.

**Remaining work:** none required. The optional ideas are in §9.

---

## 4. Repository Map

```
CLAUDE.md              # this file — context/changelog/project state
README.md              # entry point: what it is, results, quickstart
HANDOVER.md            # read-me-first for the new owner
docs/
  UNDERSTANDING.md     # deep explanation of how every part works
  IMPLEMENTATION_PLAN.md  # plain-English build plan, phase by phase
  DEPLOYMENT.md        # local run guide (venv + Docker) + troubleshooting
  API.md               # HTTP endpoint reference
  RUNBOOK.md           # operational recipes (retrain, promote, drift)
  AI_CONTEXT.md        # exhaustive machine-facing project context
  GLOSSARY.md          # ML / MLOps terminology
requirements.txt       # pinned direct deps (dev + training)
requirements-serve.txt # lean pinned deps for the serving image
.gitignore .dockerignore .gitattributes conftest.py
data/raw/hour.csv      # UCI dataset — COMMITTED (1.1 MB, 17,379 rows)
src/
  data.py              # load + leak-free feature engineering + chrono split
  train.py             # training + MLflow logging + registry + load_model
  evaluate.py          # metrics + seasonal-naive baseline comparison
  drift.py             # Evidently drift detection + HTML report
  retrain.py           # gated retraining trigger + explicit promote()
  schemas.py           # Pydantic request/response models
  app.py               # FastAPI app
models/
  model.json           # trained XGBoost model, baked into the image
  reference.csv        # drift reference (training features + predictions)
reports/
  drift_report.html    # Evidently report, served at /drift-report
  drift_summary.json   # drift summary, served at /drift
scripts/
  download_data.py     # fetch UCI hour.csv (no-op — file is committed)
  benchmark_latency.py # p50/p95/p99
  simulate_drift.py    # drifted + in-distribution serving batches
tests/                 # test_data / test_train / test_api / test_drift / test_retrain
.github/workflows/ci.yml
Dockerfile docker-compose.yml
```

Gitignored, created at runtime: `.venv/`, `mlflow.db`, `mlruns/`, `__pycache__/`,
`.pytest_cache/`, `.ruff_cache/`.

---

## 5. Key Decisions & Trade-offs

- **2026-07-03 — XGBoost over LightGBM.** Matches the resume line; CPU-native on
  tabular data; gradient boosting is fast on the target i5 with no GPU.
- **2026-07-03 — XGBoost 3.3.0 / MLflow 3.14.0 (not the spec's suggested 2.x).**
  The resolver picked current majors that install cleanly with numpy 2.5 /
  Evidently 0.7. Our API usage (XGBRegressor train/save/load; MLflow
  log-params/metrics/model + registry) is stable across the 2.x→3.x bump.
- **2026-07-03 — Model baked into the Docker image** (`COPY models/model.json`)
  instead of pulled from a remote MLflow server. A remote tracking server is
  unnecessary infra for this demo; the container serves with no external artifact
  store.
- **2026-07-03 — Drift is engineered, not natural.** The UCI dataset covers only
  2011–2012, so there is no live data stream to drift. `simulate_drift.py`
  produces a shifted batch to demonstrate detection honestly.
- **2026-07-03 — Postgres/Neon skipped.** SQLite/local files cover drift +
  retrain history for the demo. Add only if a historical dashboard needs it.
- **2026-07-03 — Evidently drift-share extraction.** Use `DataDriftPreset`; read
  `DriftedColumnsCount.value.share` from `snapshot.dict()` and compare to a
  configurable threshold. See §8 for the auto-selected statistical tests.
- **2026-07-13 — `xgboost-cpu` in the serve image (not the regular wheel).** The
  regular xgboost 3.3.0 manylinux wheel depends on ~400 MB of nvidia/nccl CUDA
  libraries a CPU-only container can never use; it pushed the image to 1.73 GB.
  `xgboost-cpu==3.3.0` is the official CPU-only build of the same package
  (`import xgboost` unchanged, predictions byte-identical). Image: 740 MB.
  Training/dev keeps the regular wheel in `requirements.txt` — the split only
  exists in `requirements-serve.txt`.
- **2026-08-25 — Localhost only; all cloud deployment removed.** On handover, the
  Fly.io + Caddy + custom-domain path was deleted rather than transferred: it
  depended on the previous owner's accounts, DNS and VPS SSH key, none of which
  transfer cleanly. Docker is retained, so any host that runs a container can
  still run this — but nothing in the repo assumes a specific one.
- **2026-08-25 — Serving port standardised to 8000.** Previously 8080 in Docker
  and 8000 for local uvicorn. One port everywhere removes a whole class of
  "why can't I reach it" confusion. Still overridable via `$PORT`.
- **2026-08-25 — `data/raw/hour.csv` committed (1.1 MB).** Previously gitignored
  and fetched from the UCI archive at setup time. Committing it removes a network
  dependency and a real failure mode (the UCI archive has been intermittently
  unavailable). `scripts/download_data.py` is kept as a fallback and no-ops when
  the file is present.

---

## 6. Version History / Changelog

- **v0.1 — 2026-07-03 — Phase 0 scaffolding.** Repo skeleton + venv; pinned deps
  installed clean (versions in §2); Evidently 0.7.21 API introspected; CLAUDE.md
  created with all nine sections.
- **v0.2 — 2026-07-03 — Phase 1 data pipeline.** `download_data.py` (UCI hour.csv),
  `src/data.py` (calendar + weather + lags t-1/24/168 + rolling 24h, reindexed to a
  gap-free hourly grid for true lags, casual/registered dropped as leakage),
  chronological split, `test_data.py` (5 pass: no-leak, order, lag/rolling hand-checks).
- **v0.3 — 2026-07-03 — Phase 2 model + MLflow.** `src/train.py` (XGBoost + MLflow
  sqlite tracking + registry), `src/evaluate.py` (RMSE/MAE/MAPE/R² + seasonal-naive
  baseline). Test RMSE 50.94 beats naive 107.22; model.json saved; `test_train.py` (3 pass).
- **v0.4 — 2026-07-03 — Phase 3 FastAPI serving.** `src/schemas.py` (Pydantic v2),
  `src/app.py` (`/health`, `/predict`, `/predict/batch`, latency middleware).
  `test_api.py`; live uvicorn smoke-tested.
- **v0.5 — 2026-07-03 — Phase 4 drift monitoring.** `src/drift.py` (Evidently 0.7.21
  DataDriftPreset, data+prediction drift, HTML report + JSON summary),
  `scripts/simulate_drift.py`, `/drift` + `/drift-report` endpoints, reference
  snapshot. Threshold 0.5 cleanly separates in-dist (0.000) from drifted (0.722).
  Exact tests recorded in §8.
- **v0.6 — 2026-07-03 — Phase 5 gated retraining.** `src/retrain.py`:
  `check_and_maybe_retrain` (drift-gated candidate training + MLflow registration,
  no auto-promote), `promote()` (explicit swap). `test_retrain.py` (3 pass).
- **v0.7 — 2026-07-03 — Phase 6 Docker (authored).** `Dockerfile` (slim, non-root,
  lean serve deps), `docker-compose.yml`, `requirements-serve.txt`. Made train.py's
  mlflow import lazy so serving excludes mlflow/evidently. Runtime deps validated
  via a serve-only venv (full API works).
- **v0.8 — 2026-07-03 — Phase 7 CI.** `.github/workflows/ci.yml` (ruff → pytest →
  smoke-train → docker build). Steps validated locally; live GH run deferred to push.
- **v0.9 — 2026-07-03 — Phase 8 deploy config (authored).** Cloud deploy config
  authored. *Superseded and removed in v1.2 — see below.*
- **v1.0 — 2026-07-03 — Phase 9 benchmarks + docs; local build complete.**
  `scripts/benchmark_latency.py` + measured p50/p95/p99 (model 1.64/2.57/3.68 ms;
  HTTP 12.3/28.7/38.1 ms). Honest README with real metrics-vs-baseline and a
  limitations section. 19 tests green.
- **v1.1 — 2026-07-13 — First push, CI green, Docker built + verified.** Pushed to
  `rohityaduvxnshi/DriftGuard`. First CI run RED: `test_promote_...` called
  `promote("1")` against the real registry, which only exists in the local
  gitignored `mlflow.db` — fresh CI clones have no registry ("Registered Model
  driftguard-demand not found"; masked locally, reproduced via fresh clone). Fixed
  by registering the served model into a throwaway per-test registry (same
  monkeypatch pattern as the sibling tests); second run GREEN — the red run
  doubles as the "CI fails on failure" verification. Docker: first build 1.73 GB
  → `xgboost-cpu` in `requirements-serve.txt` → **740 MB**; container verified
  (`/health`, `/predict` 420.19 @ ~5 ms, `/drift`). 19 tests green.
- **v1.2 — 2026-08-25 — Handover: localhost-only + full documentation set.**
  Project transferred to a new owner.
  - **Removed:** `fly.toml`, `.github/workflows/keepalive.yml`,
    `projects.config.entry.json`. All Fly.io / Caddy / VPS / DNS / custom-domain
    references stripped from every file. No deployment now depends on an account,
    a credential, or a machine belonging to the previous owner.
  - **Port standardised to 8000** in `Dockerfile` (EXPOSE, HEALTHCHECK, `$PORT`
    default) and `docker-compose.yml` (`8000:8000`), matching local uvicorn.
  - **`data/raw/hour.csv` committed** (1.1 MB) with a `.gitignore` negation, so a
    fresh clone trains and serves with no network access.
  - **Documentation set authored:** `HANDOVER.md` plus `docs/UNDERSTANDING.md`,
    `docs/IMPLEMENTATION_PLAN.md`, `docs/DEPLOYMENT.md`, `docs/API.md`,
    `docs/RUNBOOK.md`, `docs/AI_CONTEXT.md`, `docs/GLOSSARY.md`. README rewritten.
  - **Verified after the changes:** `ruff check .` clean; `pytest -q` →
    **19 passed** (192 s).

---

## 7. Running It (localhost)

> Status: **LOCAL ONLY.** There is no cloud deployment, no hosting provider, no
> domain, and no infrastructure to maintain. Everything below runs on the
> developer's own machine and needs no accounts, keys or environment variables.
> Full instructions and troubleshooting: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

**Service URL:** `http://127.0.0.1:8000` — `/health`, `/predict`, `/predict/batch`,
`/drift`, `/drift-report`, plus FastAPI's `/docs` and `/openapi.json`.

**Path A — virtualenv (development):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q                        # 19 passed
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```
macOS/Linux: `python3.12 -m venv .venv` then `.venv/bin/python` in place of the
Windows path.

**Path B — Docker:**
```powershell
docker compose up --build          # http://localhost:8000
```
or `docker build -t driftguard .` then `docker run --rm -p 8000:8000 driftguard`.

- **Env vars:** none required. `PORT` is optional and defaults to 8000.
- **Baked into the image:** `models/model.json`, `reports/drift_report.html`,
  `reports/drift_summary.json`. Regenerating any of them requires a rebuild.
- **Not in the image:** mlflow, evidently, the dataset, the tests — training,
  drift computation and retraining all run offline from the repo, not in the container.
- **Rollback:** `models/model.json` is committed, so `git checkout -- models/model.json`
  restores the known-good served model after a bad `promote()`. See
  [`docs/RUNBOOK.md`](docs/RUNBOOK.md).
- **MLflow UI (optional):** `mlflow ui --backend-store-uri sqlite:///mlflow.db`
  → `http://127.0.0.1:5000`. `mlflow.db` does not exist until you train.

---

## 8. Known Issues & Limitations

- **Drift is simulated** for the demo — the dataset has no live stream (2011–2012
  only), so `simulate_drift.py` engineers a drifted batch.
- **Dataset is historical (2011–2012)** — the model is a demonstration of the
  MLOps pipeline, not a live forecaster.
- **No feature store** — the API caller must supply the lag/rolling features.
- **MAPE (27.1%) reads high vs R² 0.943.** MAPE is dominated by low-count night
  hours (cnt as low as 1), where a tiny absolute error is a large percentage.
  RMSE/MAE/R² are the meaningful accuracy metrics here; MAPE is reported for
  completeness, not as the headline.
- **Latency numbers are sequential single-request**, not a concurrency/load test.
- **No drift history** — only the single latest `drift_summary.json`, no trend view.
- **No authentication or rate limiting** on the API — it is a local demo service.
- **Evidently auto-selects tests by batch size (CONFIRMED Phase 4).** At our
  serving-batch sizes (n≈2000–2333) `DataDriftPreset` uses **Wasserstein distance
  (normed)** for numerical columns and **Jensen-Shannon distance** for categorical
  columns, both with threshold **0.1**; a column is "drifted" when its distance ≥
  0.1. Dataset-level flag = drift_share ≥ **0.5** (our configurable threshold).
  Calibrated: in-distribution batch share **0.000** (0/18 cols); simulated-drift
  batch share **0.722** (13/18 cols). Smaller batches (<~1000) would switch to
  KS / chi-square — not hit at our sizes.

---

## 9. Next Steps

All phases (0–9) are complete and the project runs end-to-end locally with no
outstanding work. Optional extensions, in rough order of value:

- [ ] **Feature store** so the API computes lags/rolling from recent history
      server-side instead of requiring the caller to supply them. This is the
      single biggest gap between this and a real serving system.
- [ ] **Drift history store** (SQLite table + a trend endpoint/view) instead of a
      single latest-summary JSON, so drift can be watched over time.
- [ ] **Concurrency / load testing** (locust or `hey`) to turn the single-request
      latency numbers into real throughput numbers.
- [ ] **Live-accuracy monitoring** — compare predictions against actuals once
      ground truth arrives, to catch concept drift that data drift misses.
- [ ] **Authentication + rate limiting** if the service is ever exposed beyond
      localhost.
- [ ] **Slice-level candidate evaluation** in `retrain.py` (per-hour, per-season)
      so the promotion decision has more than one aggregate number behind it.
