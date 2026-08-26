# Implementation Plan

How DriftGuard was built, in the order it was built, and why that order. If you deleted the repo and started from an empty folder, this is the recipe. It is a plan, not a changelog: each phase states its intent, its dependencies, the decisions made, and the concrete conditions that meant "done".

Related: [UNDERSTANDING.md](UNDERSTANDING.md) (how the finished system works), [DEPLOYMENT.md](DEPLOYMENT.md) (local run guide), [API.md](API.md), [RUNBOOK.md](RUNBOOK.md), [GLOSSARY.md](GLOSSARY.md), [../HANDOVER.md](../HANDOVER.md).

**Commands below** show Windows PowerShell first and the macOS/Linux equivalent second. The only difference is the interpreter path: `.\.venv\Scripts\python.exe` versus `.venv/bin/python`.

---

## The guiding principle

**Build a service, not a notebook.** A notebook proves a model can be fitted. A service proves someone can own it: serve it, watch it, and decide what to do when the world changes underneath it. Three rules held for every phase:

1. **Every phase ends in something runnable** — a module or endpoint you can invoke again tomorrow and get the same answer, not a cell that produced a number once.
2. **Every phase ends in something tested**, against the phase's acceptance criteria rather than against whatever the code happens to do. 19 tests total, all hermetic: no test depends on a database, a network call, or a file that exists on only one machine.
3. **Nothing moves forward until its acceptance criteria pass.** Phase 3 starts because phase 2's tests are green, not because phase 2 "basically works".

A fourth rule emerged and is worth stating: **the interesting part of MLOps is what happens after the model is good.** Phases 0-2 get a decent model. Phases 3-9 are the actual project.

---

## Dependency order

Arrows are real dependencies, not preferences.

```
0  Scaffolding (pinned deps, repo skeleton)
│
└─ 1  Data pipeline (needs a working env)
   │
   └─ 2  Model + tracking (needs leak-free X/y and a chronological split)
      │
      ├─ 3  Serving (needs a saved model file)
      │  │
      │  ├─ 4  Drift monitoring (needs the model, to compute reference predictions)
      │  │  │
      │  │  └─ 5  Gated retraining (needs a drift signal + training code + registry)
      │  │
      │  └─ 6  Packaging (needs the app + baked model/report artifacts)
      │     │
      │     └─ 7  CI (needs tests, a training entrypoint, a Dockerfile)
      │        │
      │        └─ 8  Local deployment (needs a verified image and a run command)
      │
      └─ 9  Benchmarks + docs (needs everything above; measures the real thing)
```

Reading the branch points:

- **Drift (4) needs the model (2)**, not just the data — the reference set includes the model's own predictions, so prediction drift is detected alongside feature drift.
- **Retraining (5) needs drift (4) and tracking (2)** — the gate needs something to gate on, and the candidate needs somewhere to be registered.
- **Packaging (6) needs serving (3), not drift (5)** — the image ships the API plus two pre-generated drift artifacts; it never computes drift.
- **Benchmarks (9) come last** because measuring anything still in flux produces numbers you throw away.

---

## Phase 0 — Scaffolding

**Goal.** A repository and Python 3.12 environment where every dependency version is known and reproducible.

**Why here.** Nothing else can be trusted without it. If xgboost floats between machines, a "bug" in phase 1 may just be a version difference, and you lose a day finding that out.

**What gets built.** The skeleton (`src/`, `tests/`, `scripts/`, `data/raw/`, `models/`, `reports/`), a venv, `requirements.txt` with exact pins, `.gitignore`, `conftest.py` (a deliberately empty file whose only job is to make pytest put the repo root on `sys.path` so `from src import ...` resolves), and `CLAUDE.md` as the running project-context file.

**Key decisions.**

- *Pin exact versions, not ranges:* numpy 2.5.0, pandas 2.3.3, scikit-learn 1.9.0, xgboost 3.3.0, mlflow 3.14.0, evidently 0.7.21, fastapi 0.139.0, uvicorn[standard] 0.49.0, pydantic 2.13.4, requests 2.34.2, ruff 0.15.20, pytest 9.1.1, httpx 0.28.1. Transitive deps resolve from these.
- *XGBoost over LightGBM* — CPU-native, fast on tabular data, no GPU needed.
- *Introspect Evidently before writing against it.* Its API changed a lot across 0.x releases, so the 0.7.21 call shapes were checked in a REPL rather than trusted from memory.

**Acceptance criteria.** A clean `pip install -r requirements.txt` resolves with no conflicts; every pinned package imports; pytest runs and finds the repo root on `sys.path`.

**Verify today.**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

---

## Phase 1 — Data pipeline

**Goal.** Turn the raw UCI hourly bike-share file into a feature matrix containing no information from the future, split strictly by time.

**Why here.** Every later number — accuracy, the baseline comparison, drift shares, the retraining decision — is meaningless if the features leak. This is where being wrong is cheapest to fix and most expensive to discover late.

**What gets built.** `scripts/download_data.py` (fetches the UCI zip, extracts `hour.csv`, no-ops if present) and `src/data.py` — `load_raw()`, `build_features()`, `chronological_split()`, `to_xy()`, `load_dataset()`. Plus 5 tests in `tests/test_data.py`.

**Key decisions.**

- *Drop `casual` and `registered`.* They sum exactly to the target `cnt`. Keeping either is textbook leakage and produces an unbeatable model that is useless in production.
- *Reindex onto a gap-free hourly `DatetimeIndex` before shifting.* The raw file is missing 165 hours (0.94% of 17,379 rows). Without reindexing, `shift(24)` means "24 rows back", which near a gap is not 24 hours back.
- *Rolling stats exclude the current hour:* `cnt.shift(1)` first, then `rolling(24, min_periods=24)`. The `min_periods` forces a full contiguous window, so windows straddling a gap become NaN instead of silently averaging fewer hours.
- *Drop rows that cannot be fully populated* — warm-up rows (the first week has no `lag_168`), gap-adjacent rows, synthetic reindex rows. That is why 17,379 raw rows become **15,550** engineered rows.
- *17 features:* 8 calendar (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`), 4 weather (`temp`, `atemp`, `hum`, `windspeed`), 3 lags (`lag_1`, `lag_24`, `lag_168`), 2 rolling (`roll_mean_24`, `roll_std_24`).
- *Chronological split, never random.* 70/15/15 by position on a time-sorted frame: **train 10,885 / val 2,332 / test 2,333**. A shuffled split lets the model interpolate between neighbouring hours it has already seen, which flatters the metrics and lies about deployment.

**Acceptance criteria.** No NaNs in `X` or `y`. `casual`/`registered`/`cnt` appear in no feature list. `train.dt.max() < val.dt.min() < test.dt.min()`, each split itself time-sorted. `lag_1/24/168` hand-check equal against the raw `cnt` series at a mid-frame row. `roll_mean_24` at time *t* equals the mean of raw `cnt` over *t-24h..t-1h* inclusive, within 1e-9.

**Verify today.**

```powershell
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m pytest tests/test_data.py -q
```
```bash
.venv/bin/python -m src.data
.venv/bin/python -m pytest tests/test_data.py -q
```

---

## Phase 2 — Model and experiment tracking

**Goal.** Train an XGBoost regressor that demonstrably beats a seasonal-naive baseline, and record every run so results stay comparable.

**Why here.** It needs phase 1's splits, and everything downstream needs a saved model file: serving loads it, drift scores predictions with it, retraining compares candidates against it.

**What gets built.** `src/evaluate.py` (`regression_metrics`, `seasonal_naive_predictions`, `baseline_report`) and `src/train.py` (`PARAMS`, `train()`, `load_model()`), which writes `models/model.json` and logs to MLflow. Plus 3 tests in `tests/test_train.py`.

**Key decisions.**

- *Build the baseline first.* Two seasonal-naive predictors — "same hour yesterday" (`lag_24`) and "same hour last week" (`lag_168`) — are just the engineered lag columns, so they cost nothing. Measured test RMSE: **130.89** and **107.22**. The model must beat the stronger one.
- *Make the gate fail loudly.* `train()` returns `beats_baseline`, and `python -m src.train` raises `SystemExit` if the model loses. A model that cannot beat "look at last week" does not deserve deployment, and silently accepting one is how a project becomes theatre.
- *Early stopping on validation, final metrics on the untouched test split.* `PARAMS` sets `n_estimators=800` with `early_stopping_rounds=50` so the tree count is chosen by data, plus `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `reg_lambda=1.0`, `random_state=42`.
- *MLflow on local SQLite, not a tracking server.* `sqlite:///mlflow.db`, artifacts in `mlruns/`, experiment `driftguard`, registered model `driftguard-demand`. A server is infrastructure this project does not need — and a credential the next owner would have to be given.
- *Import mlflow lazily inside `train()`.* This one line of discipline is what later lets the serving image exclude mlflow: `src.app` imports `load_model` from `src.train`, so that import path must stay light.

**Measured result.** XGBoost test RMSE **50.94**, MAE **31.87**, MAPE 27.1%, R² **0.943** — a ~**52%** RMSE reduction versus the previous-week baseline (50.94 vs 107.22). MAPE looks high next to the R² because it is dominated by low-count night hours where `cnt` can be 1; RMSE, MAE and R² are the meaningful numbers.

**Acceptance criteria.** Perfect predictions give RMSE 0 and R² 1. `seasonal_naive_predictions(df, 24)` is exactly the `lag_24` column. The committed `models/model.json` loads from disk and still beats the baseline on test (the serving-parity check). A tiny hermetic run (40 trees, temporary tracking DB) still beats naive.

**Verify today.** The first command is the safe check; the second retrains and overwrites `models/model.json`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_train.py -q
.\.venv\Scripts\python.exe -m src.train
```
```bash
.venv/bin/python -m pytest tests/test_train.py -q
.venv/bin/python -m src.train
```

---

## Phase 3 — Serving

**Goal.** Expose the model over HTTP with real input validation and per-request latency measurement.

**Why here.** This turns a model into a service. It needs a saved model (2) and unblocks packaging (6) and the end-to-end latency benchmark (9).

**What gets built.** `src/schemas.py` (Pydantic v2 models) and `src/app.py` (`/health`, `/predict`, `/predict/batch`, latency middleware). Plus 5 tests in `tests/test_api.py`. Endpoint reference: [API.md](API.md).

**Key decisions.**

- *Load the model once, at startup*, via a FastAPI `lifespan` handler onto `app.state`. Loading per request would dominate the latency budget.
- *Validate at the boundary with typed field bounds*, not hand-written `if` statements: `season` 1-4, `mnth` 1-12, `hr` 0-23, `weekday` 0-6, binary flags 0-1, `weathersit` 1-4, continuous fields `>= 0`. Bad payloads get a 422 with a field-level explanation for free.
- *Schema field names are exactly the feature names*, so building model input is `pd.DataFrame([...])[data.FEATURES]` — one line, and column order can never silently drift out of sync with training.
- *Clamp predictions at zero* (`max(0.0, float(p))`). A regressor can emit a small negative; negative demand is not a thing.
- *Report latency two ways:* an `X-Process-Time-ms` header from middleware (whole request, validation included) and a `latency_ms` body field (prediction only). Every request is logged as `request method=... path=... status=... latency_ms=...`.
- *The caller supplies the lag and rolling features.* An honest limitation, not an oversight — see the extensions section.

**Acceptance criteria.** `GET /health` returns 200 with `model_loaded: true` and `n_features: 17`. A valid payload returns a non-negative number and non-negative `latency_ms`. Out-of-range values, missing fields, and wrong types each return **422**. `POST /predict/batch` returns one prediction per item with a matching `count`.

**Verify today.** Then open `http://127.0.0.1:8000/docs` and send the pre-filled example.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py -q
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```
```bash
.venv/bin/python -m pytest tests/test_api.py -q
.venv/bin/python -m uvicorn src.app:app --port 8000
```

---

## Phase 4 — Drift monitoring

**Goal.** Detect when incoming data stops looking like the training data, and produce both a machine-readable summary and a human-readable report.

**Why here.** It needs the model (2) to compute reference predictions, and it produces the signal phase 5 gates on.

**What gets built.** `src/drift.py` (`build_reference`, `load_reference`, `add_predictions`, `compute_drift`), `scripts/simulate_drift.py` (`make_drifted_batch`, `make_indistribution_batch`), the `/drift` and `/drift-report` endpoints, and the committed artifacts `models/reference.csv`, `reports/drift_report.html`, `reports/drift_summary.json`. Plus 3 tests in `tests/test_drift.py`.

**Key decisions.**

- *The reference set is training features **plus** the model's predictions on them.* One Evidently report then covers data drift (17 feature columns) and prediction drift (the `prediction` column) — 18 columns. Prediction drift is the more actionable signal: it means the shift actually reached the output.
- *Tell Evidently which columns are categorical.* The 8 calendar fields are small-cardinality integer codes; treating `hr` as continuous would produce nonsense distances.
- *Two thresholds, and they are different things.* Per column, Evidently auto-selects the test by column type and batch size — at this project's sizes (n ≈ 2,000-2,333) **Wasserstein distance (normed)** for numerical and **Jensen-Shannon distance** for categorical, both at threshold **0.1**. At dataset level, `dataset_drift = drift_share >= 0.5` (`DRIFT_SHARE_THRESHOLD`, configurable). Batches under roughly 1,000 rows would switch to KS / chi-square; not hit here.
- *Calibrate before trusting.* The in-distribution control batch scores drift share **0.000** (0 of 18 columns) and is not flagged; the simulated-drift batch scores **0.722** (13 of 18) and is flagged, prediction drift included. 0.5 sits in a wide gap between them — the only reason to believe the threshold means anything.
- *The drift is engineered, and the docs say so.* The dataset is 2011-2012 with no live stream, so `make_drifted_batch()` takes the real held-out test window and applies a documented shift: `temp` +0.25, `atemp` +0.25, `hum` -0.25, `windspeed` +0.20 (clipped to [0,1]), and multiplies the five count-derived history features by **1.6** — a ~60% ridership surge. Presenting this as organic drift would be the dishonest version.
- *Serving never runs Evidently.* `GET /drift` reads the pre-computed `reports/drift_summary.json` and nothing else. That keeps a heavy library out of the request path and out of the image — the constraint phase 6 cashes in.

**Acceptance criteria.** The in-distribution batch is **not** flagged and its share is below threshold (no false alarm). The simulated-drift batch **is** flagged, with `prediction_drift.drifted` true. A saving run writes real HTML (over 1,000 characters) and the JSON summary.

**Verify today.**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_drift.py -q
.\.venv\Scripts\python.exe -m scripts.simulate_drift
```
```bash
.venv/bin/python -m pytest tests/test_drift.py -q
.venv/bin/python -m scripts.simulate_drift
```

---

## Phase 5 — Gated retraining

**Goal.** React to drift by training and registering a candidate model — and by deliberately *not* deploying it.

**Why here.** It is the last phase needing new modelling logic and it needs everything before it: the drift signal, the training code, the registry, and a served model to compare against. It is also the centrepiece of the project.

**What gets built.** `src/retrain.py` — `production_metrics()`, `train_candidate()`, `check_and_maybe_retrain()`, `promote()`. Plus 3 tests in `tests/test_retrain.py`.

**Key decisions.**

- *`promoted` is always `False`.* Not "usually", not "unless the metrics look good". The function returns a recommendation string; a human runs `promote()`. Two failure modes justify this: an aggregate RMSE gain can hide a regression on a slice that matters, and the "drift" may be a broken upstream feed rather than a real shift — in which case retraining on it teaches the model the bug. Auto-deploying on a drift alarm is a reliable way to ship a worse model automatically.
- *No drift means no training at all.* `check_and_maybe_retrain()` returns `{"triggered": False, "promoted": False}` and spends no compute. The gate is the first thing, not an afterthought.
- *The candidate trains on train+val* — a larger, fresher window — with the last 10% held out purely for early stopping. The test split stays untouched, so candidate versus production is a fair comparison on data neither has seen.
- *Promotion is a file copy, made explicit.* `promote(version)` loads that MLflow registry version and overwrites `models/model.json`. One function, one obvious effect, invoked by a person who has read the report.

**Measured result.** On the simulated-drift demo the candidate scored test RMSE **46.81** against production's **50.94** — a genuine improvement — and was still not promoted. That is the point of the phase.

**Acceptance criteria.** No drift → nothing trained, `models/model.json` unchanged. Drift → a candidate is trained, gets a new registry version, reports the full metric set, `promoted` is `False`, and `models/model.json` is **byte-identical** by sha256 before and after. `promote()` writes its target file (which loads as a usable model) and leaves production `models/model.json` untouched.

**Verify today.** The second command runs the full drift → candidate demo and prints the exact promote command. Operator's version: [RUNBOOK.md](RUNBOOK.md).

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_retrain.py -q
.\.venv\Scripts\python.exe -m src.retrain
```
```bash
.venv/bin/python -m pytest tests/test_retrain.py -q
.venv/bin/python -m src.retrain
```

---

## Phase 6 — Packaging

**Goal.** A Docker image that serves the API with no external services, no artifact store, and no configuration.

**Why here.** It needs a finished app (3) and the drift artifacts (4) to bake in, and it unblocks CI, which builds the image as a test.

**What gets built.** `Dockerfile`, `docker-compose.yml`, `requirements-serve.txt`, `.dockerignore`.

**Key decisions.**

- *Split the dependency list.* `requirements-serve.txt` is the runtime subset: numpy, pandas, scikit-learn, xgboost-cpu, fastapi, uvicorn, pydantic. No mlflow, no evidently, no requests — training and drift computation happen offline.
- *Use `xgboost-cpu`, not `xgboost`.* The regular manylinux wheel pulls ~400 MB of nvidia/nccl CUDA libraries a CPU-only container can never use. `xgboost-cpu==3.3.0` is the official CPU-only build of the same package — `import xgboost` unchanged, predictions identical. First image: **1.73 GB**. This one: **740 MB**. Training keeps the regular wheel in `requirements.txt`; the split exists only in the serve file.
- *Bake the artifacts in:* `models/model.json`, `reports/drift_report.html`, `reports/drift_summary.json`. No object store, no registry call at startup, nothing to authenticate against.
- *Install dependencies before copying source*, so a code change does not invalidate the dependency layer.
- *Run as a non-root user* (`appuser`), and keep the healthcheck dependency-free — it uses `urllib.request` from the standard library rather than installing curl.
- *Port 8000 everywhere.* The container listens on `${PORT:-8000}`, compose maps host 8000 to container 8000, local uvicorn uses 8000. One number to remember.
- *`.dockerignore` excludes tests, docs, `data/`, `mlruns/`, `mlflow.db`, and `models/reference.csv`* — the reference set is only used for offline drift computation, so shipping 1.3 MB of it would be waste.

**Acceptance criteria.** The image builds from a clean context. A container from it answers `/health` with 200, `/predict` with a number, and `/drift` with the baked summary — in-container `/predict` measured about **5 ms** on the same machine. The image contains neither mlflow nor evidently.

**Verify today.** Then open `http://localhost:8000/docs`. Without compose: `docker build -t driftguard .` then `docker run --rm -p 8000:8000 driftguard`.

```powershell
docker compose up --build
```
```bash
docker compose up --build
```

---

## Phase 7 — Continuous integration

**Goal.** Make a broken commit fail visibly and automatically, before anyone runs anything by hand.

**Why here.** It needs tests to run, a training entrypoint to smoke, and a Dockerfile to build. Everything CI checks had to exist first.

**What gets built.** `.github/workflows/ci.yml` — the only workflow in the repo.

**Key decisions.**

- *Sequential steps, fail fast:* checkout → setup-python 3.12 with pip cache → `pip install -r requirements.txt` → `ruff check .` → `python scripts/download_data.py` → `pytest -q` → training smoke test → `docker build -t driftguard:ci .`. Any failure blocks. Lint runs before tests because it takes seconds, not minutes.
- *Smoke-train on real data, tiny.* `train(save=False, register=False, n_estimators=30)` proves the training path still executes end to end without spending minutes on a full fit.
- *Tests must be hermetic.* Anything touching MLflow monkeypatches `TRACKING_URI` to a pytest `tmp_path`. This was learned the hard way: a promote test originally read the local, gitignored `mlflow.db` and passed on the author's machine while failing on a fresh clone.
- *Build the image in CI.* A Dockerfile that only builds on one laptop is not a deliverable.
- *No secrets.* Nothing in the pipeline needs a token, and `hour.csv` is committed, so the download step is now a no-op and CI does not depend on UCI being reachable.

**Acceptance criteria.** The pipeline runs on pushes to `main` and on every pull request. A green run means lint clean, 19 tests passing, training executes, image builds. **A red run actually blocks** — verified rather than assumed: the pipeline went genuinely red once on the non-hermetic test above, and green after the fix.

**Verify today.** Run the same checks locally, in the same order. Expect 19 passing tests.

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```
```bash
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
```

---

## Phase 8 — Local deployment

**Goal.** One documented, credential-free way to run the whole service on a developer's own machine.

**Why here.** It is the payoff of phases 3, 6 and 7: the app works, the image builds, CI proves both. No new source is written — this phase is about the run path being real and written down.

**What gets built.** No new code. The deliverable is the verified run procedure in [DEPLOYMENT.md](DEPLOYMENT.md), plus the committed artifacts that make a fresh clone work offline: `data/raw/hour.csv` (1.1 MB), `models/model.json`, `models/reference.csv`, and the two files in `reports/`.

**Key decisions.**

- *Localhost only.* This phase was originally a cloud deployment behind a reverse proxy on a custom domain. All of that was **removed during the handover**, along with its configuration files. Nothing in the repo now refers to a hosted environment, and nothing needs one.
- *Commit the dataset.* `data/raw/hour.csv` is in git, so clone → install → run works with zero network access. `scripts/download_data.py` remains as a fallback and no-ops when the file is present.
- *Zero credentials, by design.* No API keys, no environment variables, no accounts, no `.env`. If the new owner has to ask the original author for something in order to run this, the handover failed.
- *Two supported paths, one port.* Local venv (`uvicorn src.app:app --port 8000`) for development, Docker (`docker compose up --build`) for the packaged behaviour. Both serve on 8000.

**Acceptance criteria.** A fresh clone with no network access can install, test, and serve. `http://127.0.0.1:8000/health` returns 200 on both paths. `/docs`, `/predict`, `/drift`, and `/drift-report` all respond. No step requires a secret.

**Verify today.** Then visit `http://127.0.0.1:8000/health`.

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```
```bash
.venv/bin/python -m uvicorn src.app:app --port 8000
```

---

## Phase 9 — Benchmarks and documentation

**Goal.** Replace every plausible-sounding claim with a measured number, and write documentation someone else can actually use.

**Why here.** Measuring a system that is still changing wastes the measurement. By this point nothing else moves.

**What gets built.** `scripts/benchmark_latency.py` (`bench_model`, `bench_http`, percentile reporting), the README, and this documentation set: [UNDERSTANDING.md](UNDERSTANDING.md), this plan, [DEPLOYMENT.md](DEPLOYMENT.md), [API.md](API.md), [RUNBOOK.md](RUNBOOK.md), [AI_CONTEXT.md](AI_CONTEXT.md), [GLOSSARY.md](GLOSSARY.md), [../HANDOVER.md](../HANDOVER.md).

**Key decisions.**

- *Measure two layers separately.* Raw single-row `model.predict` isolates inference cost; end-to-end `POST /predict` adds Pydantic validation, JSON serialization, and loopback. Reporting only one hides where the time goes.
- *Report percentiles, with warm-up runs discarded* — p50/p95/p99, not an average.
- *Say what the benchmark is not.* It issues sequential single requests. It is not a load test, and this project has no concurrency or throughput numbers.
- *Write the limitations down.* Drift is simulated, not natural. The dataset is historical (2011-2012), so this proves a pipeline and cannot forecast today's demand. MAPE is misleading on this target. There is no feature store, so the caller supplies lag and rolling features. Latency is single-request only. There is no drift history, just the latest summary. There is no authentication or rate limiting. There is no monitoring of live prediction accuracy, because no ground truth arrives. A portfolio project that lists its own weaknesses is more credible than one that does not.

**Measured result** (Intel i5 11th-gen, 16 GB RAM, CPU-only, single row), over 3,000 and 1,000 iterations respectively:

| Path | p50 | p95 | p99 |
|---|---|---|---|
| Raw XGBoost `predict` (model only) | 1.64 ms | 2.57 ms | 3.68 ms |
| End-to-end HTTP `POST /predict` | 12.3 ms | 28.7 ms | 38.1 ms |

**Acceptance criteria.** Every performance and accuracy claim in the docs traces to a command that produced it. The README states the baseline comparison, not just the model's score. The limitations section exists and is specific.

**Verify today,** with the server running in another terminal. Your numbers will differ — they are machine-specific.

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_latency --n 2000
.\.venv\Scripts\python.exe -m scripts.benchmark_latency --n 1000 --http http://127.0.0.1:8000/predict
```
```bash
.venv/bin/python -m scripts.benchmark_latency --n 2000
.venv/bin/python -m scripts.benchmark_latency --n 1000 --http http://127.0.0.1:8000/predict
```

---

## If you were to extend it

Five natural next phases, each solving a stated limitation. Effort estimates are rough and unmeasured.

**A feature store.** *Problem:* the caller must supply `lag_1`, `lag_24`, `lag_168`, `roll_mean_24` and `roll_std_24`, which is unrealistic — a real client knows the timestamp and the weather, not last week's ridership. *Shape:* a store of recent hourly counts plus a server-side function that computes the five history features from a timestamp before predicting; the request schema shrinks to the 12 fields a caller genuinely has. *Effort:* a day or two, most of it deciding what to do when history is missing.

**Drift history with a trend view.** *Problem:* only the latest `drift_summary.json` exists, so you can see today's drift share but not whether it has been climbing all week. *Shape:* append each `compute_drift` summary to a small SQLite table with a timestamp; add an endpoint returning the series, and a simple chart. *Effort:* small — the summary is already a flat JSON-able dict.

**Load testing.** *Problem:* the latency numbers are sequential single requests, so nothing is known about behaviour under concurrency. *Shape:* a load tool against `/predict` and `/predict/batch`, reporting throughput and latency at several concurrency levels, plus a note on worker count. *Effort:* small to run, larger to act on if it exposes a bottleneck.

**Authentication and rate limiting.** *Problem:* the API is completely open — fine for a local demo, not fine anywhere else. *Shape:* an API-key dependency on the prediction routes and a per-key rate limit. *Effort:* small, but note it would introduce the project's first secret, and having none is currently a property worth keeping.

**Live-accuracy monitoring.** *Problem:* drift detection notices that inputs changed; nothing measures whether the predictions were right. *Shape:* store each prediction with its timestamp, join the actual count when it becomes known, track rolling RMSE against the training-time number. *Effort:* the largest of the five and the most valuable — it turns "the data looks different" into "the model got worse", which is the signal that should really gate retraining.

---

## Rules the plan enforced

Any future change should keep these. They are the reasons the numbers in this repo can be trusted.

1. **No leakage, ever.** `casual`, `registered` and `cnt` are never features. Every engineered feature uses `shift`, so it can only see the past. New features get a hand-checked test like the existing lag and rolling ones.
2. **Chronological splits only.** No shuffling, no random `train_test_split`, no k-fold on time-ordered rows. Train, then validation, then test, in time order, no overlap.
3. **The model must beat the naive baseline.** `train()` raises `SystemExit` when it does not. Do not remove that check, and do not compare against a weaker baseline than the previous-week predictor.
4. **Never auto-promote.** Retraining registers a candidate and returns a recommendation; `promoted` stays `False`. Changing `models/model.json` is always a deliberate human action via `promote()`.
5. **Tests stay hermetic.** No test may depend on `mlflow.db`, `mlruns/`, network access, or any uncommitted file. Anything touching MLflow monkeypatches `TRACKING_URI` to a temporary path. The suite must pass on a fresh clone with no network.
6. **Serving stays free of mlflow and evidently.** `src.app` must not pull either library, directly or transitively — hence the lazy mlflow import in `train()` and `/drift` reading a pre-computed JSON file. If a change makes `requirements-serve.txt` need mlflow or evidently, that change is wrong.
7. **No credentials, ever.** The project must stay runnable from a clean clone with no keys, no accounts, and no environment variables.
