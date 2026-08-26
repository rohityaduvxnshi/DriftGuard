# AI_CONTEXT.md — complete machine-facing context for DriftGuard

## 1. How to use this file

This is the single machine-facing source of truth for the DriftGuard repository.
An AI assistant given only this file should be able to work on the project
correctly without reading anything else first.

Rules for using it:

- Every fact here was verified against the actual source, not inferred.
- **Do not guess anything that is not stated here.** If you need a detail this
  file does not contain, open the named file and read it.
- Where this file and a comment in the code disagree, read the code and trust the
  code — then fix this file.
- Sections 3 (invariants) and 14 (anti-mistake list) are the two that prevent the
  most damage. Read them before proposing any change.

Human-facing companions: [../README.md](../README.md) (entry point),
[UNDERSTANDING.md](UNDERSTANDING.md) (why things are the way they are),
[RUNBOOK.md](RUNBOOK.md) (how to operate it).

---

## 2. Project identity

| Field | Value |
|---|---|
| Name | DriftGuard |
| Purpose | End-to-end demand-forecasting **service** for UCI bike-share hourly demand, with drift monitoring and human-gated retraining |
| Type | Local HTTP service + offline training/monitoring pipeline. Not a notebook, not a library |
| Language | Python |
| Python version | **3.12** required (developed on 3.12.10) |
| Serving port | **8000** everywhere (local uvicorn, Docker, docker-compose) |
| Runtime | **Localhost only.** No cloud provider, no hosting account, no domain |
| Secrets | **None exist.** No API keys, no credentials, no environment variables, no `.env`. CI needs no secrets |
| Ownership | Personal portfolio project, transferred from its original author to a new owner |
| ML task | Tabular regression — predict `cnt` (bike rentals in an hour) |

---

## 3. Invariants that must never be broken

These are load-bearing. Breaking one silently invalidates the project's claims.

1. **No target leakage.** `casual`, `registered` and `cnt` must never appear in
   `src/data.py:FEATURES`. `casual + registered == cnt` exactly, so either one as a
   feature makes the model trivially "perfect" and useless.
   Guarded by `tests/test_data.py:test_no_leakage_columns`.
2. **Splits are chronological and never shuffled.** `chronological_split` slices a
   time-ordered frame by position. Never introduce `train_test_split`, `shuffle=True`,
   or K-fold. Guarded by `tests/test_data.py:test_split_strictly_time_ordered`.
3. **Lag and rolling features use only past rows, on a gap-free hourly index.**
   `build_features` reindexes onto a complete hourly `DatetimeIndex` *before*
   shifting, so `shift(k)` is a true k-hour lag. Rolling stats call `shift(1)`
   first so the current hour is excluded. Guarded by
   `test_lag_features_match_raw_by_hand` and `test_rolling_is_past_only`.
4. **The model must beat the best seasonal-naive baseline.** `src/train.py`'s
   `__main__` raises `SystemExit` when `beats_baseline` is False. Do not remove
   this gate.
5. **Retraining never promotes automatically.** `check_and_maybe_retrain` returns
   `"promoted": False` unconditionally. Promotion is only ever `promote(version)`,
   called by a human. Guarded by
   `tests/test_retrain.py:test_drift_triggers_candidate_without_promoting`, which
   asserts the served `model.json` is byte-identical (sha256) before and after.
6. **`models/model.json` changes only via `src.train.train(save=True)` or
   `src.retrain.promote()`.** Nothing else may write it.
7. **Serving code must never import `mlflow` or `evidently`.** `src/app.py` →
   `src/train.load_model` → `xgboost` only. `src/train.py` imports mlflow *lazily
   inside* `train()` precisely to preserve this. Breaking it breaks the Docker
   build, because `requirements-serve.txt` does not contain those packages.
8. **Tests stay hermetic.** Any test touching MLflow must
   `monkeypatch.setattr(<module>, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")`.
   A fresh clone has no `mlflow.db`; a non-hermetic test passes locally and fails in CI.
   This exact bug has happened once already.
9. **`FEATURES` list order is part of the model contract.** XGBoost consumes
   positional columns. `src/app.py:_to_frame` reindexes incoming payloads to
   `data.FEATURES` order for this reason. Changing the order without retraining
   silently corrupts every prediction.
10. **The serving port is 8000.** Dockerfile `EXPOSE`/`HEALTHCHECK`/`CMD` default,
    docker-compose mapping, and all documentation agree. `$PORT` overrides it.
11. **Run modules with `python -m`.** `python src/train.py` fails — the modules use
    package-relative imports (`from src import data`).

---

## 4. Repository layout

```
CLAUDE.md                    project state + changelog (AI-facing)
README.md                    entry point: problem, decisions, results, limitations
HANDOVER.md                  read-me-first for the new owner
conftest.py                  empty but load-bearing: its presence puts the repo root on sys.path for pytest
requirements.txt             pinned dev/training deps
requirements-serve.txt       pinned lean serving deps (Docker image only)
Dockerfile                   python:3.12-slim, non-root, port 8000
docker-compose.yml           local run, host 8000 -> container 8000
.dockerignore .gitignore .gitattributes
.vscode/                     committed: interpreter path, pytest + ruff config only
.github/workflows/ci.yml     the ONLY workflow
data/raw/hour.csv            UCI dataset, COMMITTED (1.1 MB, 17,379 rows)
src/__init__.py              empty
src/data.py                  load + leak-free feature engineering + chronological split
src/train.py                 XGBoost training, MLflow logging/registry, load_model
src/evaluate.py              metrics + seasonal-naive baselines
src/drift.py                 Evidently drift detection, HTML report, JSON summary
src/retrain.py               drift-gated candidate training + explicit promote()
src/schemas.py               Pydantic v2 request/response models
src/app.py                   FastAPI app
models/model.json            trained XGBoost model (1.5 MB, committed, baked into image)
models/reference.csv         drift reference: training features + predictions (1.3 MB, committed)
reports/drift_report.html    Evidently report (4.5 MB, committed, served at /drift-report)
reports/drift_summary.json   drift summary (committed, served at /drift)
scripts/__init__.py          empty, needed so tests can `from scripts.simulate_drift import ...`
scripts/download_data.py     fetch UCI hour.csv — no-ops, the file is committed
scripts/simulate_drift.py    drifted + in-distribution serving batches
scripts/benchmark_latency.py p50/p95/p99 measurement
tests/test_data.py           5 tests
tests/test_train.py          3 tests
tests/test_api.py            5 tests
tests/test_drift.py          3 tests
tests/test_retrain.py        3 tests
docs/                        this documentation set
```

**Generated at runtime, gitignored, absent from a fresh clone:**
`.venv/`, `mlflow.db`, `mlruns/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`,
`drift_history.db` (reserved, not currently produced).

**Total tests: 19.**

---

## 5. Dependencies

### `requirements.txt` — development and training

```
numpy==2.5.0            pandas==2.3.3         scikit-learn==1.9.0
xgboost==3.3.0          mlflow==3.14.0        evidently==0.7.21
fastapi==0.139.0        uvicorn[standard]==0.49.0
pydantic==2.13.4        requests==2.34.2
ruff==0.15.20           pytest==9.1.1         httpx==0.28.1
```

Verified: a clean venv installs all of these successfully and the full suite
passes (19 passed). Roughly 140 packages land, because mlflow and evidently pull
large trees (Flask, litestar, matplotlib, statsmodels, nltk, pyarrow, …).

### `requirements-serve.txt` — the Docker image only

```
numpy==2.5.0            pandas==2.3.3         scikit-learn==1.9.0
xgboost-cpu==3.3.0      fastapi==0.139.0      uvicorn[standard]==0.49.0
pydantic==2.13.4
```

Why the split: mlflow and evidently are training/analysis-only. Excluding them
keeps the image small and cold starts fast. `scikit-learn`/`scipy` remain because
`XGBRegressor` needs them.

Why `xgboost-cpu`: it is the official CPU-only build of the same package.
`import xgboost` is unchanged and predictions are identical. The regular manylinux
wheel depends on ~400 MB of nvidia/nccl CUDA libraries a CPU-only container can
never use — it took the image from 740 MB to 1.73 GB.

`requests` is used by exactly one file, `scripts/download_data.py`.

---

## 6. Data contract

**Source:** UCI Bike Sharing Dataset, hourly file. 2011-01-01 to 2012-12-31.

**Raw columns in `hour.csv`:** `instant`, `dteday`, `season`, `yr`, `mnth`, `hr`,
`holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`,
`windspeed`, `casual`, `registered`, `cnt`.

**Row counts:**

| Stage | Rows |
|---|---|
| Raw `hour.csv` | 17,379 |
| Missing hours in the raw data | 165 (0.94%) |
| After feature engineering (warm-up + gap-adjacent rows dropped) | **15,550** |
| Train (70%) | 10,885 — 2011-01-08 04:00 → 2012-06-12 09:00 |
| Validation (15%) | 2,332 — 2012-06-12 10:00 → 2012-09-17 13:00 |
| Test (15%) | 2,333 — 2012-09-17 14:00 → 2012-12-31 23:00 |

**Target:** `cnt` — total rentals in that hour.

**Features — exactly 17, in this order** (`src/data.py:FEATURES`):

| # | Name | Group | Type | Range / meaning |
|---|---|---|---|---|
| 1 | `season` | calendar | int | 1 winter, 2 spring, 3 summer, 4 fall |
| 2 | `yr` | calendar | int | 0 = 2011, 1 = 2012 |
| 3 | `mnth` | calendar | int | 1–12 |
| 4 | `hr` | calendar | int | 0–23 |
| 5 | `holiday` | calendar | int | 0 / 1 |
| 6 | `weekday` | calendar | int | 0–6 |
| 7 | `workingday` | calendar | int | 0 / 1 |
| 8 | `weathersit` | calendar | int | 1 clear … 4 heavy rain/snow |
| 9 | `temp` | weather | float | normalized ≈ [0,1] — **not** degrees |
| 10 | `atemp` | weather | float | normalized ≈ [0,1] — "feels like" |
| 11 | `hum` | weather | float | normalized ≈ [0,1] — **not** percent |
| 12 | `windspeed` | weather | float | normalized ≈ [0,1] |
| 13 | `lag_1` | history | float | `cnt` 1 hour ago |
| 14 | `lag_24` | history | float | `cnt` 24 hours ago (same hour yesterday) |
| 15 | `lag_168` | history | float | `cnt` 168 hours ago (same hour last week) |
| 16 | `roll_mean_24` | history | float | mean of `cnt` over the previous 24 h, current hour excluded |
| 17 | `roll_std_24` | history | float | std of `cnt` over the previous 24 h, current hour excluded |

**Column-role split used by Evidently:**
- `data.CATEGORICAL` = the 8 calendar columns
- `data.NUMERICAL` = the 4 weather + 3 lag + 2 rolling columns (9)
- `drift.NUMERICAL` = `data.NUMERICAL + ["prediction"]` (10) → 18 drift columns total

**Never features:** `casual`, `registered` (they sum exactly to `cnt`), `cnt`
itself, `instant`, `dteday`, `dt`.

---

## 7. Module reference

### `src/data.py`

Constants: `RAW_PATH` (`<repo>/data/raw/hour.csv`), `TARGET = "cnt"`,
`LAG_HOURS = [1, 24, 168]`, `ROLL_WINDOW = 24`, `CALENDAR`, `WEATHER`,
`LAG_FEATURES`, `ROLL_FEATURES`, `FEATURES`, `CATEGORICAL`, `NUMERICAL`.

| Function | Signature | Returns | Side effects |
|---|---|---|---|
| `load_raw` | `(path: Path\|str = RAW_PATH) -> pd.DataFrame` | Raw frame plus a `dt` datetime column, sorted by `dt`, index reset | none |
| `build_features` | `(raw: pd.DataFrame) -> pd.DataFrame` | Columns `dt` + `FEATURES` + `TARGET`, NaNs dropped | none |
| `chronological_split` | `(df, train_frac=0.70, val_frac=0.15) -> tuple[DataFrame, DataFrame, DataFrame]` | `(train, val, test)`, positional slices, no shuffle | none |
| `to_xy` | `(df) -> tuple[pd.DataFrame, pd.Series]` | `(df[FEATURES], df[TARGET])` | none |
| `load_dataset` | `(path=RAW_PATH) -> pd.DataFrame` | `build_features(load_raw(path))` | none |

`python -m src.data` prints row count, feature list and the three split date ranges.

### `src/train.py`

Constants: `MODEL_PATH` (`<repo>/models/model.json`),
`TRACKING_URI = "sqlite:///<repo>/mlflow.db"`, `EXPERIMENT = "driftguard"`,
`REGISTERED_MODEL = "driftguard-demand"`, `PARAMS`.

`PARAMS` exactly:
```python
n_estimators=800, max_depth=6, learning_rate=0.05, subsample=0.8,
colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
objective="reg:squarederror", eval_metric="rmse",
early_stopping_rounds=50, n_jobs=-1, random_state=42
```

| Function | Signature | Returns | Side effects |
|---|---|---|---|
| `load_model` | `(path=MODEL_PATH) -> XGBRegressor` | Loaded model | reads `model.json` |
| `train` | `(*, save=True, register=True, n_estimators: int\|None = None) -> dict` | see below | writes `model.json` when `save`; creates/updates `mlflow.db` + `mlruns/`; registers a model version when `register` |

`train()` return dict:
```python
{"run_id": str, "best_iteration": int,
 "metrics": {"rmse": float, "mae": float, "mape": float, "r2": float},
 "baseline": {"naive_prev_day": {...}, "naive_prev_week": {...}, "best_rmse": float},
 "beats_baseline": bool}
```

`mlflow` and `src.evaluate` are imported **inside** `train()` — deliberately, so
importing `src.train` for `load_model` does not pull mlflow. Do not hoist them.

`python -m src.train` prints the comparison and raises `SystemExit` if the model
does not beat the baseline.

### `src/evaluate.py`

| Function | Signature | Returns |
|---|---|---|
| `regression_metrics` | `(y_true, y_pred) -> dict[str, float]` | keys `rmse`, `mae`, `mape` (percent), `r2` |
| `seasonal_naive_predictions` | `(df, lag: int = 24) -> np.ndarray` | `df[f"lag_{lag}"].to_numpy()` — the naive forecast *is* the lag column |
| `baseline_report` | `(df) -> dict` | `{"naive_prev_day": {...}, "naive_prev_week": {...}, "best_rmse": float}` |

No side effects. `best_rmse` is the **lower** (harder to beat) of the two.

### `src/drift.py`

Constants: `REFERENCE_PATH` (`models/reference.csv`), `REPORT_PATH`
(`reports/drift_report.html`), `SUMMARY_PATH` (`reports/drift_summary.json`),
`PRED_COL = "prediction"`, `NUMERICAL`, `CATEGORICAL`,
`DRIFT_SHARE_THRESHOLD = 0.5`, `_DATA_DEFINITION`.

| Function | Signature | Returns | Side effects |
|---|---|---|---|
| `add_predictions` | `(df, model=None) -> pd.DataFrame` | copy of `df` + a `prediction` column, clamped at 0 | loads `model.json` if `model` is None |
| `build_reference` | `(save: bool = True, model=None) -> pd.DataFrame` | training features + predictions | writes `models/reference.csv` when `save` |
| `load_reference` | `() -> pd.DataFrame` | reference frame | builds and saves it if the file is missing |
| `compute_drift` | `(current, reference=None, *, threshold=DRIFT_SHARE_THRESHOLD, model=None, save_report=True, save_summary=True) -> dict` | summary, below | writes the HTML report and/or the JSON summary per the flags |

`compute_drift` return dict:
```python
{"n_current": int, "n_reference": int, "n_columns": int,
 "drift_share": float, "n_drifted_columns": int, "threshold": float,
 "dataset_drift": bool,
 "prediction_drift": {"drifted": bool, "method": str, "score": float, "threshold": float},
 "drifted_columns": list[str], "methods_used": list[str], "report_path": str,
 "per_column": {col: {"method": str, "score": float, "threshold": float, "drifted": bool}}}
```

Evidently 0.7.21 API in use: `Report([DataDriftPreset()]).run(current_ds, reference_ds)`
returns a snapshot; `snapshot.dict()["metrics"]` is scanned for a metric name starting
with `DriftedColumnsCount` (giving `value.share` and `value.count`) and for each
`ValueDrift` entry (giving `config.column`, `config.method`, `config.threshold`, `value`).

### `src/retrain.py`

| Function | Signature | Returns | Side effects |
|---|---|---|---|
| `_splits` | `() -> tuple` | `chronological_split(load_dataset())` | none |
| `production_metrics` | `(model=None) -> dict` | test metrics of the currently served model | loads `model.json` if needed |
| `train_candidate` | `(register: bool = True) -> dict` | `{"run_id": str, "version": int\|None, "metrics": {...}}` | MLflow run; registers a new version when `register` |
| `check_and_maybe_retrain` | `(current_batch, *, threshold=drift.DRIFT_SHARE_THRESHOLD, save_report=True, save_summary=True) -> dict` | see below | may write drift artifacts and create an MLflow run/version. **Never writes `model.json`** |
| `promote` | `(version: str \| int) -> str` | confirmation string | **overwrites `models/model.json`** from the named registry version |

`check_and_maybe_retrain` returns, when no drift:
```python
{"triggered": False, "drift_share": float, "promoted": False}
```
and when drift is detected:
```python
{"triggered": True, "drift_share": float,
 "production": {"metrics": {...}},
 "candidate": {"run_id": str, "version": int, "metrics": {...}},
 "candidate_improves_rmse": bool,
 "promoted": False,          # ALWAYS False
 "recommendation": str}
```

The candidate trains on `concat([train, val])`; the last 10% of that window is held
out purely for early stopping, so the test set stays untouched and
candidate-vs-production is apples to apples.

### `src/schemas.py`

`PredictionRequest` (all 17 features, bounds in section 8), `PredictionResponse`
(`predicted_cnt`, `model_name`, `latency_ms`), `BatchPredictionRequest`
(`items: list[PredictionRequest]`, `min_length=1`), `BatchPredictionResponse`
(`predictions`, `count`, `latency_ms`), `HealthResponse` (`status`, `model_loaded`,
`model_name`, `n_features`).

### `src/app.py`

Constants: `ROOT`, `DRIFT_SUMMARY`, `DRIFT_REPORT`.

Private helpers: `_to_frame(items)` builds a DataFrame reindexed to `data.FEATURES`;
`_predict(model, items)` predicts and clamps each output with `max(0.0, float(p))`.

`lifespan(app)` loads the model once into `app.state.model` at startup.
`log_latency` is an HTTP middleware: logs every request and sets the
`X-Process-Time-ms` response header.

Routes: `health`, `predict`, `predict_batch`, `drift_summary`, `drift_report` —
see section 8.

### `scripts/download_data.py`

`RAW_DIR`, `TARGET`, `URLS` (current UCI URL then a legacy mirror), `HEADERS`.
`download() -> Path` returns immediately if `hour.csv` exists, otherwise tries each
URL, extracts `hour.csv` from the zip, and raises `SystemExit` if all fail.
Because the dataset is committed, this is now a no-op in practice.

### `scripts/simulate_drift.py`

| Function | Signature | Returns |
|---|---|---|
| `make_indistribution_batch` | `(n: int = 2000, seed: int = 1) -> pd.DataFrame` | control batch sampled from the reference — should NOT flag |
| `make_drifted_batch` | `() -> pd.DataFrame` | the held-out test window with a documented shift applied |

The shift: `temp` +0.25, `atemp` +0.25, `hum` −0.25, `windspeed` +0.20 (all clipped
to [0,1]), and `lag_1`, `lag_24`, `lag_168`, `roll_mean_24`, `roll_std_24` each
multiplied by 1.6.

Running `python -m scripts.simulate_drift` writes both drift artifacts and prints
the resulting share.

### `scripts/benchmark_latency.py`

`_percentiles(lat_ms) -> dict` (`n`, `mean`, `p50`, `p95`, `p99`, `max`),
`_sample_payload() -> dict` (first test-split row), `bench_model(n, warmup=100)`,
`bench_http(url, n, warmup=50)`, `_fmt(tag, p)`.
CLI: `--n` (default 2000) and `--http <url>` (optional).

---

## 8. HTTP API contract

Base URL: `http://127.0.0.1:8000`.

| Method | Path | Success | Notes |
|---|---|---|---|
| GET | `/health` | 200 | `{"status": "ok"\|"degraded", "model_loaded": bool, "model_name": "driftguard-demand", "n_features": 17}` |
| POST | `/predict` | 200 / 422 | body below |
| POST | `/predict/batch` | 200 / 422 | `{"items": [<request>, ...]}`, at least 1 item |
| GET | `/drift` | 200 always | the summary JSON plus `"report_url": "/drift-report"`; if no summary exists returns `{"status": "no_report", "message": ..., "report_url": ...}` |
| GET | `/drift-report` | 200 / 404 | the Evidently HTML; 404 with a JSON body before a report is generated |
| GET | `/docs` | 200 | Swagger UI, free from FastAPI |
| GET | `/openapi.json` | 200 | OpenAPI schema |

Request body for `/predict` — all 17 fields required:

```json
{
  "season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0,
  "weekday": 1, "workingday": 1, "weathersit": 1,
  "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.19,
  "lag_1": 300.0, "lag_24": 420.0, "lag_168": 400.0,
  "roll_mean_24": 210.5, "roll_std_24": 150.2
}
```

Measured response for exactly that payload:
```json
{"predicted_cnt": 484.91, "model_name": "driftguard-demand", "latency_ms": 3.1}
```

Pydantic bounds (a violation returns **422**): `season` 1–4, `yr` ≥ 0, `mnth` 1–12,
`hr` 0–23, `holiday` 0–1, `weekday` 0–6, `workingday` 0–1, `weathersit` 1–4,
`temp`/`atemp`/`hum`/`windspeed` ≥ 0, and all five history features ≥ 0.

Every response carries `X-Process-Time-ms` (whole request, set by middleware).
The `latency_ms` field in the body measures only the model call.

**The caller must supply the lag and rolling features.** There is no feature store;
the dataset is historical. Compute them from your own recent history: `lag_1` =
count one hour ago, `lag_24` = same hour yesterday, `lag_168` = same hour last week,
`roll_mean_24`/`roll_std_24` = mean and standard deviation of the previous 24 hourly
counts with the current hour excluded.

Not implemented: authentication, rate limiting, API versioning, async batching.

---

## 9. Artifact inventory

| Artifact | Size | Generated by | Consumed by | Safe to regenerate? |
|---|---|---|---|---|
| `data/raw/hour.csv` | 1.1 MB | `scripts/download_data.py` (committed on purpose) | `src/data.py` | Only with network access to UCI. **Do not delete.** |
| `models/model.json` | 1.5 MB | `src.train.train(save=True)` or `src.retrain.promote()` | `src/app.py`, `src/drift.py`, `src/retrain.py`, Docker image | Yes, but a retrain changes predictions. Committed, so `git checkout` restores it |
| `models/reference.csv` | 1.3 MB | `src.drift.build_reference()` | `src.drift.compute_drift`, `scripts/simulate_drift.py` | Yes — rebuilt automatically if missing. **Must be rebuilt after retraining**, or drift results are meaningless |
| `reports/drift_report.html` | 4.5 MB | `src.drift.compute_drift(save_report=True)` | `GET /drift-report`, Docker image | Yes — `python -m scripts.simulate_drift` |
| `reports/drift_summary.json` | 3.6 KB | `src.drift.compute_drift(save_summary=True)` | `GET /drift`, Docker image | Yes — same command |
| `mlflow.db`, `mlruns/` | varies | any MLflow run | MLflow UI, `promote()` | Yes, but run history is lost. **Gitignored — never commit them** |

The three artifacts baked into the Docker image are `models/model.json`,
`reports/drift_report.html`, `reports/drift_summary.json`. Regenerating any of them
requires an image rebuild to take effect in a container.

---

## 10. Measured numbers

All measured on the build machine: Intel i5 11th-gen, 16 GB RAM, no GPU, Windows.

**Accuracy** — test set, 2,333 hours:

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Seasonal-naive, same hour previous **day** (`lag_24`) | 130.89 | — | — | — |
| Seasonal-naive, same hour previous **week** (`lag_168`) | 107.22 | — | — | — |
| **XGBoost** | **50.94** | **31.87** | 27.1% | **0.943** |
| Retraining candidate (train+val window) | 46.81 | — | — | — |

XGBoost cuts test RMSE ~52% versus the stronger baseline (50.94 vs 107.22).

MAPE reads high next to R² 0.943 because it is dominated by low-count night hours
(`cnt` as low as 1), where a small absolute error is a huge percentage. RMSE, MAE
and R² are the meaningful metrics. **This is documented behaviour, not a bug.**

**Latency** — single row, sequential requests, `scripts/benchmark_latency.py`:

| Path | p50 | p95 | p99 | Iterations |
|---|---|---|---|---|
| Raw XGBoost `predict` | 1.64 ms | 2.57 ms | 3.68 ms | 3,000 |
| End-to-end HTTP `POST /predict` | 12.3 ms | 28.7 ms | 38.1 ms | 1,000 |

In-container `/predict` measured ≈ 5 ms. These are **not** load tests — no
concurrency was measured.

**Drift calibration** — 18 columns (17 features + `prediction`):

| Batch | Drift share | Drifted columns | Flagged? |
|---|---|---|---|
| In-distribution control | 0.000 | 0 / 18 | No |
| Simulated drift | 0.722 | 13 / 18 | Yes, including prediction drift |

Evidently auto-selects the test by column type and batch size. At n ≈ 2,000–2,333 it
uses **Wasserstein distance (normed)** for numerical columns and **Jensen-Shannon
distance** for categorical columns, both with per-column threshold **0.1**. Batches
under ~1,000 rows would switch to KS / chi-square — not reached here. Dataset drift
is flagged when `drift_share >= 0.5`.

**Other:** Docker image **740 MB** (1.73 GB before the `xgboost-cpu` swap).
Test suite: **19 passed** in ~150–195 s. Clean-venv install: ~140 packages.

---

## 11. Command reference

All commands run from the repository root.

**Setup**
```powershell
py -3.12 -m venv .venv                                     # Windows
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
```bash
python3.12 -m venv .venv                                   # macOS / Linux
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Below, `PY` means `.\.venv\Scripts\python.exe` on Windows and `.venv/bin/python`
on macOS/Linux.

**Verify**
```
PY -m pytest -q          # 19 passed
PY -m ruff check .       # All checks passed!
```

**Serve**
```
PY -m uvicorn src.app:app --port 8000
PY -m uvicorn src.app:app --port 8000 --reload   # development
```

**Inspect / train / monitor**
```
PY -m src.data                      # row counts + split date ranges
PY -m src.train                     # retrain -> model.json + MLflow (OVERWRITES model.json)
PY -m scripts.simulate_drift        # regenerate drift report + summary
PY -m src.retrain                   # full drift -> gated candidate demo
PY -m scripts.benchmark_latency --n 2000
PY -m scripts.benchmark_latency --n 1000 --http http://127.0.0.1:8000/predict
PY -m mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
```

**Docker**
```
docker compose up --build
docker build -t driftguard .
docker run --rm -p 8000:8000 driftguard
```

**Promote a candidate** (explicit, human-gated)
```
PY -c "from src.retrain import promote; print(promote(2))"
```

**Undo a bad promotion**
```
git checkout -- models/model.json
```

---

## 12. Common tasks, step by step

### Add a feature
1. `src/data.py` — add the column inside `build_features`, using only past rows.
2. `src/data.py` — add its name to the right group constant (`CALENDAR`, `WEATHER`,
   `LAG_FEATURES` or `ROLL_FEATURES`) so it lands in `FEATURES`, and confirm it is
   in `CATEGORICAL` or `NUMERICAL`.
3. `src/schemas.py` — add the field to `PredictionRequest` with sensible bounds.
4. Retrain: `PY -m src.train`. The old `model.json` expects 17 columns and will
   fail or mispredict until you do.
5. Rebuild the drift reference: `PY -c "from src.drift import build_reference; build_reference()"`.
6. Regenerate drift artifacts: `PY -m scripts.simulate_drift`.
7. Update `tests/test_api.py:VALID` and the `n_features` assertion in `test_health`.
8. `PY -m pytest -q`.

Tests that catch mistakes: `test_no_nan_in_model_matrix`, `test_no_leakage_columns`,
`test_health` (feature count), `test_rolling_is_past_only`.

### Change a hyperparameter
1. Edit `src/train.py:PARAMS`.
2. `PY -m src.train`. It exits non-zero if the result stops beating the baseline.
3. `PY -m pytest -q` — `test_saved_model_loads_and_predicts_reasonably` re-checks
   the committed model against the baseline.
4. Update the metrics tables in `../README.md` and section 10 here.

### Add an endpoint
1. `src/schemas.py` — request/response models if needed.
2. `src/app.py` — the route. Do **not** import mlflow or evidently (invariant 7).
3. `tests/test_api.py` — a test.
4. `docs/API.md` — document it.

### Change the drift threshold
1. `src/drift.py:DRIFT_SHARE_THRESHOLD` (currently `0.5`).
2. Re-check calibration: `PY -m scripts.simulate_drift` should still flag (0.722)
   and `tests/test_drift.py:test_in_distribution_no_flag` should still pass (0.000).
   Lower → more sensitive, more false alarms. Higher → real drift may be missed.

### Retrain the production model
1. Back it up: `cp models/model.json models/model.json.bak` (or rely on git).
2. `PY -m src.train`.
3. Rebuild the reference and drift artifacts (drift is meaningless against a
   reference built from a different model).
4. `PY -m pytest -q`.
5. Rebuild the Docker image if you use it.

### Promote a candidate
1. `PY -m src.retrain` — read the recommendation and the candidate version.
2. Compare candidate vs production test RMSE. Consider per-slice behaviour: an
   aggregate gain can hide a regression.
3. `PY -c "from src.retrain import promote; print(promote(<version>))"`.
4. `PY -m pytest -q`, then a live `/predict` sanity check.
5. Rebuild the reference and drift artifacts.

### Update the Docker image
1. Change code or regenerate a baked artifact.
2. `docker build -t driftguard .`
3. `docker run --rm -p 8000:8000 driftguard`, then check `/health`.
   Remember: `models/model.json`, `reports/drift_report.html` and
   `reports/drift_summary.json` are copied at build time, so editing them on disk
   does nothing to a running container.

---

## 13. Failure modes and their causes

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Ran `python src/train.py`, or ran from outside the repo root | `cd` to the repo root and use `python -m src.train` |
| `ModuleNotFoundError` under pytest | `conftest.py` missing or pytest run from elsewhere | Keep `conftest.py` at the root; run `pytest` from the root |
| `FileNotFoundError: models/model.json` | Artifact deleted | `git checkout -- models/model.json`, or `python -m src.train` |
| API returns 500 on startup | Model file missing or corrupt | as above |
| `/drift-report` returns 404 | No report generated yet | `python -m scripts.simulate_drift` |
| `/drift` returns `{"status": "no_report"}` | No summary yet | same command |
| `RestException: Registered Model 'driftguard-demand' not found` | Clean clone has no `mlflow.db`; a test or call hit the real registry | Train once, or make the test hermetic (invariant 8) |
| CI green locally, red on a fresh clone | A test depends on gitignored local state | Monkeypatch `TRACKING_URI` to `tmp_path` |
| `[Errno 2] No such file or directory: ...statsmodels\tsa\vector_ar\tests\JMulTi_results\...` during `pip install` on Windows | Windows 260-character path limit; the venv sits at a deep path | Clone to a shorter path (e.g. `C:\dev\DriftGuard`) or enable Windows long-path support. **Confirmed reproducible.** |
| `pip install` resolves nothing / wrong wheels | Not Python 3.12 | Check `python --version`; recreate the venv with 3.12 |
| Port 8000 already in use | Another process holds it | Windows: `netstat -ano \| findstr :8000` then `taskkill /PID <pid> /F`. POSIX: `lsof -ti:8000 \| xargs kill` |
| `docker: command not found` / daemon errors | Docker Desktop not installed or not running | Start Docker Desktop; it is optional — the venv path works without it |
| Container starts but `/health` never passes | Wrong port mapping | The container listens on `$PORT`, default 8000. Map `-p 8000:8000` |
| `pytest` takes 2–3 minutes | Two tests train real models on real data | Expected. Narrow with `-k` while iterating |
| Predictions look implausible | `FEATURES` order changed without retraining, or lag features supplied in the wrong units | Check invariant 9; lag features are raw counts, not normalized |
| Drift always flags | `models/reference.csv` is stale relative to `models/model.json` | Rebuild the reference after any retrain/promote |
| Drift never flags | Threshold raised, or the batch really is in-distribution | Check `DRIFT_SHARE_THRESHOLD` and `per_column` scores in the summary |

---

## 14. Things an assistant will get wrong if not told

1. **The drift is engineered on purpose. Do not "fix" it.** The dataset ends in
   2012 and has no live stream, so `make_drifted_batch()` applies a documented
   synthetic shift. This is honest demonstration, not a bug or a hack.
2. **`mlflow.db` and `mlruns/` do not exist in a clean clone.** They are gitignored
   and created on the first training run. Never commit them. Never write a test
   that assumes they exist.
3. **There is no cloud deployment and no `fly.toml`.** Fly.io, Caddy, a VPS, DNS
   and a keep-alive cron were all removed during the handover. Do not recreate
   them, and do not reference them as current state.
4. **The API caller supplies lag features because there is intentionally no feature
   store.** This is a documented limitation, not an oversight to patch silently.
5. **MAPE of 27.1% next to R² 0.943 is expected and explained.** Do not "fix" the
   metric or the model in response to it.
6. **Predictions are clamped at zero deliberately** (`max(0.0, float(p))`) — demand
   cannot be negative. Do not remove the clamp.
7. **`python src/train.py` fails.** Use `python -m src.train`. Same for
   `src.retrain`, `src.data`, `scripts.simulate_drift`, `scripts.benchmark_latency`.
8. **Evidently 0.7.21's API differs from older tutorials.** It is
   `Report([DataDriftPreset()]).run(current, reference)` with `Dataset.from_pandas`
   and `DataDefinition`, and results are read from `snapshot.dict()["metrics"]`.
   Older `Report(metrics=[...])` / `report.as_dict()` examples will not work.
9. **`mlflow` is imported lazily inside `train()` on purpose.** Hoisting it to the
   top of `src/train.py` breaks the serving image, which has no mlflow installed.
10. **`conftest.py` looks empty but is load-bearing** — its presence is what puts
    the repo root on `sys.path` for pytest. Do not delete it.
11. **`docker-compose.yml` is a convenience, not the deployment.** There is no
    orchestration to maintain.
12. **`reports/drift_report.html` is 4.5 MB and committed on purpose** so
    `/drift-report` works from a clean clone and inside the image.
13. **Never auto-promote.** If asked to "make retraining automatic", implement the
    candidate/registration half and stop at the promotion boundary, or say
    explicitly that you are changing a core design decision.

---

## 15. Related documents

| Document | What it covers |
|---|---|
| [../README.md](../README.md) | Entry point: problem, decisions, measured results, limitations |
| [../HANDOVER.md](../HANDOVER.md) | Read-me-first for the new owner |
| [../CLAUDE.md](../CLAUDE.md) | Project state and changelog |
| [UNDERSTANDING.md](UNDERSTANDING.md) | Deep explanation of how each piece works and why |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | Plain-English build plan, phase by phase |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Local run guide (venv + Docker) and troubleshooting |
| [API.md](API.md) | Human-facing HTTP endpoint reference |
| [RUNBOOK.md](RUNBOOK.md) | Operational tasks: retrain, promote, regenerate drift |
| [GLOSSARY.md](GLOSSARY.md) | ML / MLOps terminology, each term tied to where it appears here |
