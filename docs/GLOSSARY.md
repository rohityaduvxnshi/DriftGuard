# Glossary

Every term the other DriftGuard docs use, in plain English, plus where it actually
shows up in this codebase. This is a lookup table — read the entry you need and
go back to what you were doing.

Sibling docs: [UNDERSTANDING.md](UNDERSTANDING.md) ·
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) ·
[DEPLOYMENT.md](DEPLOYMENT.md) · [API.md](API.md) · [RUNBOOK.md](RUNBOOK.md) ·
[AI_CONTEXT.md](AI_CONTEXT.md) · [../README.md](../README.md) ·
[../HANDOVER.md](../HANDOVER.md)

---

## Machine learning basics

**Feature** — An input column the model reads to make a prediction.
In DriftGuard: the 17 columns in `src/data.py:FEATURES` (calendar, weather, lags, rolling stats).

**Target / label** — The number you are trying to predict; the "right answer" during training.
In DriftGuard: `src/data.py:TARGET = "cnt"`, total bike rentals in that hour.

**Regression** — Predicting a continuous number (as opposed to classification, which predicts a category).
In DriftGuard: `XGBRegressor` with `objective="reg:squarederror"` in `src/train.py:PARAMS`.

**Training / validation / test split** — Three disjoint slices of the data: train fits the model, validation tunes it, test is touched only once at the end to report honest numbers.
In DriftGuard: `src/data.py:chronological_split()` gives 70/15/15 → train 10,885 / val 2,332 / test 2,333 rows.

**Overfitting** — The model memorises quirks of the training data and does worse on data it has not seen.
In DriftGuard: guarded against by early stopping on the validation split and by never fitting on the test split.

**Hyperparameter** — A setting you choose before training (tree depth, learning rate), as opposed to a weight the model learns.
In DriftGuard: all of them live in one dict, `src/train.py:PARAMS`.

**Gradient boosting** — Builds many small decision trees in sequence, each one correcting the errors of the trees before it.
In DriftGuard: the whole model. Chosen because it is fast and strong on tabular data with no GPU.

**XGBoost** — A widely used, CPU-friendly gradient-boosting library.
In DriftGuard: `xgboost==3.3.0` for training; the Docker image installs `xgboost-cpu==3.3.0`, the official CPU-only build of the same package (`import xgboost` is unchanged).

**Early stopping** — Stop adding trees once validation error stops improving, instead of always using the full budget.
In DriftGuard: `early_stopping_rounds=50`, evaluated on the validation split (`eval_set=[(X_va, y_va)]` in `src/train.py:train()`). The chosen tree count is logged as `best_iteration`.

**Tree depth** — How many decision splits deep each tree can grow. Deeper trees capture more interactions and overfit more easily.
In DriftGuard: `max_depth=6`.

**Learning rate** — How much each new tree is allowed to move the prediction. Lower is slower but usually more accurate.
In DriftGuard: `learning_rate=0.05`, paired with a large tree budget (`n_estimators=800`) plus early stopping.

**Subsample** — Fitting each tree on a random fraction of the rows (and, with `colsample_bytree`, of the columns) so trees differ from each other.
In DriftGuard: `subsample=0.8`, `colsample_bytree=0.8`.

**Regularisation** — Penalties that keep the model simpler than it could be, trading a little training accuracy for better generalisation.
In DriftGuard: `reg_lambda=1.0` (L2 on leaf weights) and `min_child_weight=3` (a leaf needs enough evidence to exist).

**Random seed / reproducibility** — A fixed number that makes "random" choices repeatable, so the same code gives the same result twice.
In DriftGuard: `random_state=42` in `src/train.py:PARAMS`; sampling seeds in `scripts/simulate_drift.py` (`seed=1`, `random_state=0`).

---

## Time-series specifics

**Time series** — Data where each row has a timestamp and the order matters; rows are not independent.
In DriftGuard: one row per hour, 2011-01-01 to 2012-12-31, 17,379 raw rows.

**Lag feature** — The value of something a fixed time ago, used as an input for now.
In DriftGuard: `lag_1`, `lag_24`, `lag_168` — rentals 1 hour, 1 day and 1 week ago (`src/data.py:LAG_HOURS = [1, 24, 168]`).

**Rolling statistic** — A summary (mean, standard deviation) over a moving window of recent history.
In DriftGuard: `roll_mean_24` and `roll_std_24` over the previous 24 hours, computed as `cnt.shift(1).rolling(24, min_periods=24)` so the current hour is excluded.

**Seasonality** — Patterns that repeat on a fixed cycle: hour of day, day of week, time of year.
In DriftGuard: covered by the calendar features (`hr`, `weekday`, `mnth`, `season`) and by the 24h/168h lags.

**Chronological split** — Splitting by time instead of at random: train on the past, test on the future.
In DriftGuard: `src/data.py:chronological_split()`, no shuffle. A random split would let the model see future hours and inflate the scores.

**Warm-up rows** — Early rows that cannot have their lag/rolling features filled in, because there is not enough history before them.
In DriftGuard: dropped by the final `.dropna()` in `build_features()`. Together with gap-adjacent rows this is why 17,379 raw rows become 15,550 engineered rows.

**Data leakage** — Information reaching the model that would not be available at prediction time, making offline scores look better than reality.
In DriftGuard: `casual` and `registered` sum exactly to `cnt`, so both are dropped and never become features. `tests/test_data.py:test_no_leakage_columns` enforces it.

**Look-ahead bias** — The time-series flavour of leakage: using a value from the future (including the current hour's own target) as an input.
In DriftGuard: prevented by reindexing onto a gap-free hourly `DatetimeIndex` before shifting, so `shift(k)` is a true k-hour lag rather than "k rows back". The raw file is missing 165 hours (0.94%), which is exactly why this matters. Checked by `test_lag_features_match_raw_by_hand` and `test_rolling_is_past_only`.

**Seasonal-naive baseline** — The dumbest sensible forecast: "the same hour last day/last week". If a model cannot beat it, the model is not earning its keep.
In DriftGuard: `src/evaluate.py:seasonal_naive_predictions()` and `baseline_report()`. Measured test RMSE 130.89 (previous day) and 107.22 (previous week) versus 50.94 for XGBoost.

---

## Evaluation metrics

**RMSE (root mean squared error)** — Average error in the target's own units, with big misses punished disproportionately. **Lower is better.**
In DriftGuard: the headline metric. Test RMSE 50.94 rentals, about 52% below the best naive baseline (107.22). Computed in `src/evaluate.py:regression_metrics()`.

**MAE (mean absolute error)** — Average size of the error, treating all misses proportionally. **Lower is better.**
In DriftGuard: test MAE 31.87 rentals. Being well under RMSE tells you a minority of large misses drives RMSE.

**MAPE (mean absolute percentage error)** — Average error as a percentage of the true value. **Lower is better.**
In DriftGuard: test MAPE 27.1%, and deliberately *not* the headline. Quiet night hours can have `cnt` as low as 1, where being off by a few rentals is a huge percentage. Reported for completeness only.

**R² (coefficient of determination)** — Share of the variation in the target the model explains. 1.0 is perfect, 0 is no better than always predicting the mean. **Higher is better.**
In DriftGuard: test R² 0.943.

---

## MLOps and lifecycle

**MLOps** — The engineering around a model: reproducible training, versioning, deployment, monitoring, and a defensible story for when and how the model gets replaced.
In DriftGuard: the point of the whole repo. The model itself is ordinary; the pipeline around it is the deliverable.

**Experiment tracking** — Recording every training attempt (parameters, metrics, artifacts) so results can be compared and reproduced later.
In DriftGuard: MLflow with a local SQLite backend, `sqlite:///<repo>/mlflow.db`, experiment name `driftguard`.

**Run** — One tracked execution of training, with its parameters and metrics attached.
In DriftGuard: created by `with mlflow.start_run()` in `src/train.py:train()`; the candidate run is named `retrain-candidate` and tagged `stage=candidate`.

**Artifact** — A file produced by a run and stored alongside it: the serialised model, an input example, a report.
In DriftGuard: artifacts land in the gitignored `mlruns/` directory. `models/model.json` is the separate, committed copy that actually gets served.

**Model registry** — A catalogue of named models with numbered versions, so "which model is that?" has an answer.
In DriftGuard: MLflow's registry, model name `driftguard-demand`. A fresh clone has no registry until you run `python -m src.train`.

**Model version** — One numbered entry in the registry.
In DriftGuard: created by the `registered_model_name=REGISTERED_MODEL` argument to `mlflow.xgboost.log_model()` in `src/train.py` and `src/retrain.py`.

**Candidate model** — A newly trained model that is being *considered*, not used. It has been registered but is serving no traffic.
In DriftGuard: `src/retrain.py:train_candidate()`. The demo candidate scored test RMSE 46.81 against production's 50.94 — better, and still not promoted.

**Promotion** — The explicit act of making a candidate the model that serves traffic.
In DriftGuard: `src/retrain.py:promote(version)`, a separate human-invoked function that loads a registry version and overwrites `models/model.json`. Nothing calls it automatically.

**Rollback** — Going back to a previous model after a bad one ships.
In DriftGuard: call `promote()` again with the older version number. `models/model.json` is also committed to git, so `git checkout -- models/model.json` restores the shipped model. (There is no cloud release history — cloud deployment was removed during the handover.)

**Serving** — Running the trained model behind an interface other software can call.
In DriftGuard: FastAPI in `src/app.py`, on `http://127.0.0.1:8000`. The model is loaded once at startup by the `lifespan` handler, not per request.

**Inference** — Producing a prediction from a trained model; the read path, as opposed to training.
In DriftGuard: `src/app.py:_predict()`, which also clamps output at zero (`max(0.0, float(p))`) because demand cannot be negative.

**Latency** — How long one request takes, wall-clock.
In DriftGuard: measured by middleware, returned in the `X-Process-Time-ms` header on every response and in the `latency_ms` body field on prediction responses.

**Percentile latency (p50 / p95 / p99)** — The median, and the levels 95% and 99% of requests come in under. Percentiles show the slow tail that an average hides.
In DriftGuard: measured by `scripts/benchmark_latency.py` on an Intel i5 11th-gen, CPU-only, single row — model-only 1.64 / 2.57 / 3.68 ms, end-to-end HTTP `POST /predict` 12.3 / 28.7 / 38.1 ms. Sequential single requests, not a load test.

**Cold start** — The extra delay on the first request while the process starts and loads the model.
In DriftGuard: locally this is just uvicorn startup plus one model load; there is no scale-to-zero platform to wake (that infrastructure was removed during the handover). The Docker `HEALTHCHECK` allows a 25-second start period.

**Health check** — A cheap endpoint that answers "is this process actually able to serve?".
In DriftGuard: `GET /health` returns `{status, model_loaded, model_name, n_features}`; the Dockerfile `HEALTHCHECK` polls it with a stdlib `urllib` one-liner (no curl in the image).

**Container image** — A packaged filesystem plus start command, so the service runs the same anywhere Docker runs.
In DriftGuard: `Dockerfile`, based on `python:3.12-slim`, 740 MB. It installs only `requirements-serve.txt` and bakes in `models/model.json`, `reports/drift_report.html` and `reports/drift_summary.json`.

**Non-root user** — Running the container process as an unprivileged account, so a compromise inside the container is less useful to an attacker.
In DriftGuard: `RUN useradd --create-home appuser` followed by `USER appuser` in the Dockerfile.

**Continuous integration (CI)** — Automation that builds and tests every push, so breakage is caught before it lands.
In DriftGuard: `.github/workflows/ci.yml`, the only workflow. Sequential steps: install → `ruff check .` → download data (a no-op now that `hour.csv` is committed) → `pytest -q` → a tiny training smoke test → `docker build`. Any failure blocks. It needs no secrets.

**Linting** — Static checks for style and obvious mistakes, no execution required.
In DriftGuard: `ruff check .`, run locally and as a CI step.

**Hermetic test** — A test that depends on nothing outside itself: no shared database, no network, no state left by a previous run.
In DriftGuard: the MLflow tests monkeypatch `TRACKING_URI` to a pytest `tmp_path`, so they never touch the developer's `mlflow.db`. This was a real bug once — a test read the local registry, passed on the author's machine, and failed on a fresh CI clone.

**Smoke test** — A quick end-to-end run that proves the plumbing works, without checking quality in depth.
In DriftGuard: the CI step calling `train(save=False, register=False, n_estimators=30)` — 30 trees on the real data, asserting only that it produces metrics.

---

## Drift

**Drift** — The live data no longer looking like the data the model was trained on, so yesterday's accuracy is no longer a promise.
In DriftGuard: `src/drift.py`, using Evidently 0.7.21.

**Data drift** — The *inputs* have shifted: warmer weather, different traffic mix, a renamed upstream field.
In DriftGuard: measured across the 17 feature columns.

**Prediction drift** — The *outputs* have shifted, whatever the inputs did. Often the first visible symptom.
In DriftGuard: the reference file carries a `prediction` column, so one report covers features plus predictions — 18 columns total. Surfaced separately as `prediction_drift` in the summary JSON.

**Concept drift** — The relationship between inputs and target changes, so the same inputs should now produce a different answer. Detecting it needs real outcomes to compare against.
In DriftGuard: **not detected** — no ground truth ever arrives after a prediction. Listed as a known limitation, not solved.

**Reference dataset** — The "this is normal" snapshot that live data is compared against.
In DriftGuard: `models/reference.csv` — the training-split features plus the served model's predictions on them, built by `src/drift.py:build_reference()`.

**Current batch** — The window of recent data being checked against the reference.
In DriftGuard: the `current` argument to `compute_drift()`; in the demo it comes from `scripts/simulate_drift.py`.

**Drift share** — The fraction of monitored columns that individually count as drifted. One number for the whole dataset.
In DriftGuard: `drift_share` in `reports/drift_summary.json`. Measured 0.000 for the in-distribution control batch and 0.722 (13 of 18 columns) for the drifted batch.

**Statistical distance** — A number saying how far apart two distributions are. Bigger means less alike.
In DriftGuard: Evidently picks the measure per column and records it in `methods_used` and `per_column[...]["method"]`.

**Wasserstein distance (normed)** — "Earth mover's distance": how much probability mass you would have to move, and how far, to turn one distribution into the other. Used for numerical columns.
In DriftGuard: auto-selected for the 12 numerical columns (weather, lags, rolling, `prediction`) at these batch sizes, per-column threshold 0.1.

**Jensen-Shannon distance** — A symmetric, bounded measure of how different two probability distributions are. Used for categorical columns.
In DriftGuard: auto-selected for the 8 calendar columns (`src/data.py:CATEGORICAL`), per-column threshold 0.1.

**Kolmogorov-Smirnov (KS) test** — A classic statistical test comparing two continuous distributions via their largest cumulative gap.
In DriftGuard: **not used at these batch sizes.** Evidently would switch to it for numerical columns on batches under roughly 1,000 rows; this project's batches are about 2,000-2,333 rows.

**Chi-square test** — The categorical counterpart: compares observed category counts against expected ones.
In DriftGuard: **not used at these batch sizes**, for the same reason as KS.

**Threshold** — The line where a number becomes an alert. Two levels here: per column, and for the dataset as a whole.
In DriftGuard: per-column distance ≥ 0.1 marks a column drifted (Evidently's default at these sizes); dataset drift is flagged when `drift_share >= 0.5`.

**False alarm** — Flagging drift when nothing has actually changed. Enough of them and people stop reading the alerts.
In DriftGuard: checked directly. `tests/test_drift.py:test_in_distribution_no_flag` feeds a batch drawn from the reference and asserts no flag; that batch measures 0.000 drift share, well clear of the 0.5 threshold.

---

## This project's own vocabulary

**`FEATURES`** — The canonical, ordered list of the 17 model inputs.
In DriftGuard: `src/data.py:FEATURES = CALENDAR + WEATHER + LAG_FEATURES + ROLL_FEATURES`. Order matters — `src/app.py:_to_frame()` reindexes incoming request rows into exactly this order before predicting.

**`TARGET`** — The name of the column being predicted.
In DriftGuard: `src/data.py:TARGET = "cnt"`.

**`DRIFT_SHARE_THRESHOLD`** — The dataset-level drift trip-wire, in one place so it can be tuned.
In DriftGuard: `src/drift.py:DRIFT_SHARE_THRESHOLD = 0.5`, overridable per call via the `threshold` keyword on `compute_drift()` and `check_and_maybe_retrain()`.

**`models/reference.csv`** — The committed drift baseline (1.3 MB): training features plus the served model's predictions on them.
In DriftGuard: read by `src/drift.py:load_reference()`, rebuilt by `build_reference()` if missing.

**`reports/drift_summary.json`** — The machine-readable result of the last drift run: shares, per-column methods and scores, drifted column names, the dataset flag.
In DriftGuard: written by `compute_drift()` and served verbatim by `GET /drift`. Serving only *reads* this file — the API never runs Evidently, which is why the Docker image does not install it.

**Gated retraining** — Drift triggers *training and registration* of a new model, never deployment. A human decides whether it ships.
In DriftGuard: `src/retrain.py:check_and_maybe_retrain()`. It returns `promoted: False` unconditionally, and `tests/test_retrain.py` asserts the sha256 of `models/model.json` is unchanged after a drift-triggered retrain. The reasoning: an aggregate metric win can hide a regression on an important slice, and the "drift" may be a broken upstream feed rather than a real shift.

**Naive-baseline gate** — Training refuses to pass silently unless the model beats the best seasonal-naive forecast.
In DriftGuard: `python -m src.train` raises `SystemExit("Model does not beat naive baseline — investigate before proceeding.")`. `train()` also returns `beats_baseline` for programmatic callers.

**Served model** — The single model file the API actually loads and predicts with.
In DriftGuard: `models/model.json` (1.5 MB, committed, baked into the Docker image), loaded via `src/train.py:load_model()`. Only `promote()` ever writes it.

**Candidate** — A registered model version that is not being served. See *Candidate model* above.
In DriftGuard: produced by `train_candidate()`, which fits on train+val (a larger, fresher window), holds out the last 10% of that window for early stopping only, and scores on the same untouched test set so the comparison is fair.

**Engineered drift** — Drift that was deliberately manufactured, because the dataset is historical and there is no live stream to drift naturally. Said out loud rather than presented as real.
In DriftGuard: `scripts/simulate_drift.py:make_drifted_batch()` takes the real held-out test window and applies a documented shift — `temp` +0.25, `atemp` +0.25, `hum` -0.25, `windspeed` +0.20 (clipped to [0,1]) — then multiplies the five count-derived history features by 1.6, a ~60% ridership surge. `make_indistribution_batch()` is the control.

---

## Tooling

**pandas / numpy** — The dataframe and numeric-array libraries every step here is built on.
In DriftGuard: `pandas==2.3.3`, `numpy==2.5.0`. Feature engineering is pandas `shift()` and `rolling()`.

**scikit-learn** — General ML toolkit; used here only for its metric functions and as an XGBoost dependency.
In DriftGuard: `scikit-learn==1.9.0`, imported in `src/evaluate.py` for `root_mean_squared_error`, `mean_absolute_error`, `r2_score`.

**MLflow** — Experiment tracking plus a model registry. Runs locally here; no server to stand up.
In DriftGuard: `mlflow==3.14.0`, backed by `mlflow.db` and `mlruns/` (both gitignored). UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open `http://127.0.0.1:5000`.

**Evidently** — Drift and data-quality reporting; produces both a JSON summary and an HTML report.
In DriftGuard: `evidently==0.7.21`, `Report([DataDriftPreset()]).run(current, reference)` in `src/drift.py`. Used offline only, never in the serving path.

**FastAPI** — Python web framework that derives request validation and API docs from type hints.
In DriftGuard: `fastapi==0.139.0`, `src/app.py`. `GET /docs` and `GET /openapi.json` come free.

**Pydantic** — The data-validation library FastAPI uses; a typed model per request and response.
In DriftGuard: `pydantic==2.13.4`, `src/schemas.py`. Field bounds (`hr` 0-23, `season` 1-4, …) are what turns a malformed payload into a 422 instead of a bad prediction.

**uvicorn** — The ASGI server that actually runs the FastAPI app.
In DriftGuard: `uvicorn[standard]==0.49.0`. Local: `python -m uvicorn src.app:app --port 8000`.

**Docker / docker compose** — Build and run the service in a container; compose saves you the long `docker run` line.
In DriftGuard: `Dockerfile` and `docker-compose.yml`, host port 8000 mapped to container port 8000. See [DEPLOYMENT.md](DEPLOYMENT.md).

**pytest** — The test runner. `conftest.py` at the repo root puts the repo on `sys.path` so `from src import ...` works.
In DriftGuard: `pytest==9.1.1`, 19 tests across five files. Run with `python -m pytest -q`.

**ruff** — Fast Python linter and formatter checker.
In DriftGuard: `ruff==0.15.20`, run as `python -m ruff check .` and as the first CI step after install.

**GitHub Actions** — Runs the CI workflow on push to `main` and on every pull request.
In DriftGuard: `.github/workflows/ci.yml`, the only workflow file.

**Virtual environment (venv)** — A per-project Python install so this project's pinned versions do not fight another project's.
In DriftGuard: `.venv/` (gitignored). Windows PowerShell `py -3.12 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`; macOS/Linux `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt`.
