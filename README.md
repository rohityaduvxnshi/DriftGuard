# DriftGuard

An end-to-end demand-forecasting **service** for UCI bike-share hourly demand.
Not a notebook — it trains a tracked model, serves predictions over HTTP, monitors
for data and prediction drift, and has a gated retraining story. It was built to
demonstrate production **ownership** of a model, CPU-only, on free tooling. It runs
entirely on localhost; nothing here needs an account, API key, environment variable,
or any credential.

> **Honesty notes up front.** The dataset is historical (2011–2012), so this is a
> demonstration pipeline, not a live forecaster — it cannot predict today's demand.
> Drift is **engineered**, not natural: there is no live stream to drift, so
> `scripts/simulate_drift.py` applies a documented shift to a real held-out window.
> Every number below was measured on the build machine (Intel i5 11th-gen, 16 GB RAM,
> no GPU), and each accuracy number sits next to the baseline it beats.

**New here?** Read [HANDOVER.md](HANDOVER.md) first — it is the read-me-first for
whoever owns this repo now. Everything deeper lives in [`docs/`](docs/), indexed at
the bottom of this file.

## The problem

Predict the next hour's bike-share ridership (`cnt`) from calendar, weather, and
recent-demand signals — and, more importantly, *keep that model honest*: detect when
incoming data drifts away from what the model was trained on, and retrain defensibly
rather than blindly.

## Pipeline

```
data/raw/hour.csv  (committed — a fresh clone needs no network)
  -> feature engineering: calendar + weather + lags t-1/24/168 + rolling 24h
                          (17,379 raw rows -> 15,550 usable, 17 features)
  -> chronological split, no shuffle  (train 10,885 / val 2,332 / test 2,333)
  -> XGBoost regressor  --- tracked in MLflow (params, metrics, model, registry)
  -> FastAPI service on port 8000
       /health  /predict  /predict/batch  /drift  /drift-report  /docs
  -> Evidently drift monitoring (data + prediction drift) --- HTML report
  -> gated retraining candidate (registered in MLflow, NOT auto-promoted)
  -> Docker image (740 MB) -> GitHub Actions CI -> runs on localhost
```

## Key decisions

**XGBoost over LightGBM.** Gradient boosting is CPU-native and fast on tabular data,
with no GPU needed. `src/train.py:PARAMS` pins the configuration (800 trees, depth 6,
lr 0.05, `early_stopping_rounds=50`, `random_state=42`). LightGBM would be a drop-in.

**Leak-free features.** `casual` + `registered` sum exactly to the target `cnt`, so
both are dropped and never become features. Lags and rolling stats are computed after
reindexing onto a complete gap-free hourly `DatetimeIndex` (the raw data is missing
165 hours, 0.94%), so `shift(k)` is a true k-hour lag rather than "k rows back".
Rolling stats `shift(1)` before `rolling(24, min_periods=24)`, so the current hour is
excluded. Rows that cannot be fully populated are dropped — that is the 17,379 →
15,550 gap. The split is strictly chronological.

**A seasonal-naive gate.** "Same hour yesterday" and "same hour last week" are the
baselines a demand model has to beat to be worth anything. `src/evaluate.py` computes
both, and running `python -m src.train` raises `SystemExit` if the trained model does
not beat the better of the two.

**MLflow local, model file baked into the image.** Tracking is
`sqlite:///mlflow.db` with artifacts in `mlruns/` — both gitignored and created on
your first training run. There is no remote tracking server: unnecessary infra for a
demo, and the container then serves with no external artifact store.

**Gated retraining, never auto-deploy.** Drift registers a *candidate*; promotion is
an explicit human call. An aggregate metric gain can hide a regression on an
important slice, and the "drift" may be a broken upstream feed rather than a real
shift. See [Gated retraining](#gated-retraining) below.

**Lean serving image.** `mlflow` and `evidently` are training/analysis-only.
`requirements-serve.txt` pulls just numpy, pandas, scikit-learn, `xgboost-cpu`,
FastAPI, uvicorn and Pydantic, and `/drift` serves a pre-computed summary rather than
recomputing. `xgboost-cpu` is the official CPU-only build of the same package
(`import xgboost` unchanged, predictions identical); the regular wheel drags ~400 MB
of nvidia/nccl CUDA libraries a CPU-only container can never use. That one swap took
the image from 1.73 GB to **740 MB**.

## Metrics vs. baseline (test set, 2,333 hours)

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Seasonal-naive (same hour, previous day) | 130.89 | — | — | — |
| Seasonal-naive (same hour, previous week) | 107.22 | — | — | — |
| **XGBoost** | **50.94** | **31.87** | 27.1% | **0.943** |

**XGBoost cuts test RMSE by ~52%** vs the stronger (previous-week) seasonal-naive
baseline (50.94 vs 107.22).

> MAPE reads high (27.1%) next to R² 0.943 because it is dominated by low-count night
> hours (`cnt` as low as 1), where a tiny absolute error is a huge percentage.
> RMSE / MAE / R² are the meaningful accuracy metrics here; MAPE is reported for
> completeness, not as the headline.

### Inference latency (Intel i5 11th-gen, CPU-only, single row)

| Path | p50 | p95 | p99 |
|---|---|---|---|
| Raw XGBoost `predict` (model only) | 1.64 ms | 2.57 ms | 3.68 ms |
| End-to-end HTTP `POST /predict` | 12.3 ms | 28.7 ms | 38.1 ms |

Measured over 3,000 and 1,000 iterations respectively with
`scripts/benchmark_latency.py`. The HTTP figure adds Pydantic validation, JSON
serialization, and a loopback round-trip from a synchronous client. These are
sequential single requests — **not** a load test. The same `/predict` measured about
5 ms inside the Docker container on the same machine.

## Drift detection

The reference (`models/reference.csv`) is the **training** feature distribution plus
the served model's predictions on it. One report therefore covers both **data drift**
(17 feature columns) and **prediction drift** (the `prediction` column) — 18 columns.
Batches are compared with **Evidently 0.7.21** (`DataDriftPreset`).

At this project's batch sizes (~2,000–2,333 rows) Evidently auto-selects
**Wasserstein distance (normed)** for numerical columns and **Jensen-Shannon
distance** for categorical ones, both with a per-column threshold of 0.1. Dataset
drift is flagged when the share of drifted columns is ≥ **0.5**
(`DRIFT_SHARE_THRESHOLD` in `src/drift.py`). Calibrated, measured:

- in-distribution batch → drift share **0.000** (0/18 columns) → no flag
- simulated-drift batch → drift share **0.722** (13/18 columns) → flagged, including
  prediction drift

The drifted batch is the real held-out test window with a documented shift applied:
`temp` +0.25, `atemp` +0.25, `hum` −0.25, `windspeed` +0.20 (clipped to [0,1]), and
the five count-derived history features multiplied by 1.6 (a ~60% ridership surge).
Serving never runs Evidently — `GET /drift` just reads
`reports/drift_summary.json`, which is why the image can exclude the library.

## Gated retraining

`src/retrain.py:check_and_maybe_retrain(current_batch)` computes drift on an incoming
batch. No drift, nothing happens. On drift it measures the currently served model,
trains a **candidate** on a fresher, larger window (train + validation), evaluates it
on the same untouched test set, and registers it as a new MLflow version.

`promoted` is **always** `False`. In the demo run the candidate reached test RMSE
**46.81** against production's **50.94** — a real improvement — and was still not
promoted. Swapping the served model is a separate explicit call, `promote(version)`,
which overwrites `models/model.json`. `tests/test_retrain.py` asserts that
`model.json` is byte-identical (sha256) before and after a drift-triggered retrain.

## Run it locally

Everything below runs offline: `data/raw/hour.csv`, `models/model.json` and the drift
report are all committed. Windows PowerShell, from the repo root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe -m pytest -q                       # 19 tests
.\.venv\Scripts\python.exe -m ruff check .                    # lint
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000 # http://127.0.0.1:8000/docs
```

macOS / Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m uvicorn src.app:app --port 8000
```

Or via Docker (same port, both platforms):

```bash
docker compose up --build      # http://localhost:8000
```

Note: `src/train.py` and `src/retrain.py` use package-relative imports, so run them
as modules (`python -m src.train`), not as `python src/train.py`. Full command list
and troubleshooting: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Limitations

- **Drift is simulated, not natural** — the dataset has no live stream.
- **The dataset is historical (2011–2012)** — this proves the pipeline, not a live
  forecast.
- **MAPE (27.1%) is misleading** on this target — see the caveat above.
- **No feature store** — the API caller must supply the lag and rolling features. A
  real streaming system would compute them from recent history.
- **Latency is single-request, not load-tested** — no concurrency or throughput
  numbers exist.
- **No drift history** — only the single latest `drift_summary.json`, no trend.
- **No authentication or rate limiting** on the API — it is a local demo service.
- **No monitoring of live prediction accuracy** — no ground truth ever arrives.
- Cloud deployment was removed during the handover; this runs on localhost only.

## What I'd do next

- A small drift-history store (SQLite) plus a trend view, instead of one
  latest-summary JSON.
- A feature store so the API can compute lags and rolling stats from recent history
  rather than the caller supplying them.
- Concurrency and load testing, and request batching if the numbers call for it.
- Slice-level evaluation (night hours, holidays, weather regimes) so a promotion
  decision rests on more than aggregate RMSE.

## Documentation index

| File | What it is |
|---|---|
| [HANDOVER.md](HANDOVER.md) | Read-me-first for the new owner: what you have, what to run, what was removed |
| [docs/UNDERSTANDING.md](docs/UNDERSTANDING.md) | Deep explanation of how every piece works and why |
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Plain-English build plan, phase by phase |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Local run guide (venv + Docker) and troubleshooting |
| [docs/API.md](docs/API.md) | HTTP endpoint reference with example payloads |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Operational tasks: retrain, promote, regenerate drift |
| [docs/AI_CONTEXT.md](docs/AI_CONTEXT.md) | Exhaustive machine-readable project context |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | ML/MLOps terms used throughout these docs |
| [CLAUDE.md](CLAUDE.md) | Project state and changelog, written for AI assistants |
