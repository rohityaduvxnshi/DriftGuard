# DriftGuard

An end-to-end demand-forecasting **service** for UCI bike-share hourly demand.
Not a notebook — it trains a tracked model, serves predictions over HTTP, monitors
for data/prediction drift, and has a gated retraining story. Built to demonstrate
production **ownership** of a model, CPU-only, on free tooling.

> **Honesty notes up front:** the dataset is historical (2011–2012), so this is a
> demonstration pipeline, not a live forecaster. Drift is **engineered** for the
> demo (there is no live stream to drift). Every number below is measured on the
> build machine (Intel i5 11th-gen, 16 GB RAM, no GPU); each accuracy number sits
> next to the baseline it beats.

## The problem

Predict the next hour's bike-share ridership (`cnt`) from calendar, weather, and
recent-demand signals — and, more importantly, *keep that model honest in
production*: detect when incoming data drifts away from what the model was trained
on, and retrain defensibly rather than blindly.

## Pipeline

```
UCI hour.csv
  → feature engineering (calendar + weather + lags t-1/24/168 + rolling 24h)
  → chronological split (no shuffle)
  → XGBoost regressor  ── tracked in MLflow (params, metrics, model, registry)
  → FastAPI service  (/predict, /predict/batch, /health, /drift, /drift-report)
  → Evidently drift monitoring (data + prediction drift)  ── HTML report
  → gated retraining candidate (registered, NOT auto-promoted)
  → Docker → GitHub Actions CI → Fly.io behind Caddy at driftguard.dash-board.in
```

## Key decisions

- **XGBoost over LightGBM.** Gradient boosting is CPU-native and fast on tabular
  data; no GPU needed. (LightGBM would be a drop-in.)
- **Leak-free features.** `casual` + `registered` sum exactly to the target `cnt`,
  so both are dropped. Lags/rolling stats are computed on a gap-free hourly grid
  (the raw data is missing 165 hours) so `shift(k)` is a true k-hour lag, and every
  feature uses only past rows. The split is strictly chronological.
- **Seasonal-naive baseline.** The model is only allowed to ship if it beats
  "same hour yesterday / last week" on test RMSE.
- **MLflow local (SQLite + `mlruns/`), model baked into the image.** No remote
  tracking server — unnecessary infra for a free deployment. The container serves
  with no external artifact store.
- **Gated retraining, never auto-deploy.** Drift registers a *candidate*; promotion
  is an explicit human step. Auto-promoting an unvetted model is bad MLOps.
- **Lean serving image.** `mlflow`/`evidently` are training/analysis-only; the
  serving path pulls just XGBoost + FastAPI, and `/drift` serves a pre-computed
  summary rather than recomputing.

## Metrics vs. baseline (measured on test set, 2,333 hours)

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Seasonal-naive (same hour, previous week) | 107.22 | — | — | — |
| Seasonal-naive (same hour, previous day)  | 130.89 | — | — | — |
| **XGBoost** | **50.94** | **31.87** | 27.1% | **0.943** |

**XGBoost cuts test RMSE by ~52%** vs. the stronger (previous-week) seasonal-naive
baseline (50.94 vs 107.22).

> MAPE reads high (27.1%) relative to R² because it's dominated by low-count night
> hours (`cnt` as low as 1), where a tiny absolute error is a large percentage.
> RMSE / MAE / R² are the meaningful accuracy metrics here.

### Inference latency (Intel i5 11th-gen, CPU-only, single row)

| Path | p50 | p95 | p99 |
|---|---|---|---|
| Raw XGBoost `predict` | 1.64 ms | 2.57 ms | 3.68 ms |
| End-to-end HTTP `POST /predict` | 12.3 ms | 28.7 ms | 38.1 ms |

(Raw inference is ~1.6 ms; the HTTP figure adds FastAPI validation, JSON
serialization, and loopback via a synchronous client. Measured over 3,000 /
1,000 requests respectively — `scripts/benchmark_latency.py`.)

## Drift detection

Reference = the training feature distribution plus the model's predictions on it.
A serving batch is compared with **Evidently 0.7.21** (`DataDriftPreset`), covering
both **data drift** (features) and **prediction drift** (the `prediction` column).

At our batch sizes (~2,000–2,333) Evidently auto-selects **Wasserstein distance
(normed)** for numerical columns and **Jensen-Shannon distance** for categorical
columns (both threshold 0.1). We flag dataset drift when the share of drifted
columns ≥ **0.5**. Calibrated, measured:

- in-distribution batch → drift share **0.000** (0/18 columns) → no flag ✅
- simulated-drift batch → drift share **0.722** (13/18 columns) → flagged, incl.
  prediction drift ✅

`scripts/simulate_drift.py` produces the drifted batch (a later time window +
warmer/drier weather regime + a demand surge) and writes `reports/drift_report.html`.

## Gated retraining

When drift crosses the threshold, `src/retrain.py` trains a **candidate** on a
fresher window (train + validation), evaluates it on the same held-out test set,
and registers it as a new MLflow version. It **does not** touch the served model.
In the demo the candidate reaches test RMSE **46.81** (vs production 50.94) — an
improvement — but promotion is still a separate explicit call (`promote()`) that
swaps `models/model.json`, because an aggregate gain can hide a slice regression
and the "drift" could be a data-quality bug.

## Run it locally

```bash
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe scripts/download_data.py          # UCI hour.csv
./.venv/Scripts/python.exe -m src.train                      # train + MLflow + model.json
./.venv/Scripts/python.exe -m scripts.simulate_drift         # drift report
./.venv/Scripts/python.exe -m uvicorn src.app:app --reload   # serve
./.venv/Scripts/python.exe -m pytest -q                      # 19 tests
```

## What didn't work / limitations

- **Drift is simulated, not natural.** The dataset is 2011–2012 with no live
  stream, so a realistic drift had to be engineered. It's clearly labeled as such.
- **The model is a demonstration.** Historical data means it can't forecast today's
  demand; it proves the pipeline, not a production forecast.
- **MAPE is misleading on this target** (low-count hours) — see above. Reported for
  completeness, not as the headline.
- **Free-tier cold starts.** Fly scale-to-zero wakes in ~30–60 s; a keep-alive cron
  mitigates but doesn't eliminate it.
- **Serving image not built/measured in the build session** (no Docker on the build
  machine). The runtime dependency set was validated by running the full API from a
  serve-only virtualenv; the real `docker build` runs in CI and on deploy.
- **Single-row serving latency, not load-tested.** The p50/p95/p99 numbers are
  sequential single-request latencies, not throughput under concurrency.

## What I'd do next

- Real deployment on Fly.io + Caddy (config authored; see `CLAUDE.md` §7), then
  pin the verified rollback command and the measured image size.
- A small drift-history store (SQLite/Postgres) + a trend view, instead of a single
  latest-summary JSON.
- A feature store so the API can compute lags/rolling from recent history rather
  than the caller supplying them.
- Concurrency/load testing and, if needed, batching.

---

Full project state, decisions, versions, and the deployment record live in
[`CLAUDE.md`](CLAUDE.md).
