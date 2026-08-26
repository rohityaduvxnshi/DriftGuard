# HANDOVER — read this first

Welcome. This file is the front door for the new owner of DriftGuard. Read it once,
top to bottom (about ten minutes), then follow the reading order in the table below.

## What you've been given

DriftGuard is a complete demand-forecasting **service** for UCI bike-share hourly
demand — not a notebook. Raw `hour.csv` goes through leak-free feature engineering
(calendar, weather, lags at 1/24/168 hours, 24-hour rolling stats) into an XGBoost
regressor tracked in MLflow, which is then served over HTTP by FastAPI, monitored
for drift by Evidently, and wrapped in a **human-gated** retraining path that
trains a candidate model but never deploys it on its own. There is a Dockerfile,
a docker-compose file, a GitHub Actions CI pipeline, and 19 tests that all pass on
a fresh clone.

It is worth owning because it covers the part of ML work most portfolios skip.
Anyone can fit a model in a notebook; this repo answers the follow-up questions —
how is it served, how do you know when it goes stale, what happens when it does,
and how do you prove the model beats the dumb baseline. The numbers are measured:
test RMSE **50.94** against the best seasonal-naive baseline of **107.22** (about a
52% cut), R² **0.943**, model-only latency p50 **1.64 ms**, end-to-end HTTP
`POST /predict` p50 **12.3 ms**. The limitations are written down just as plainly in
[README.md](README.md) and [docs/UNDERSTANDING.md](docs/UNDERSTANDING.md) — the data
is historical (2011–2012), the drift is engineered, and there is no feature store.

## What changed when it was handed to you

- **All cloud and VPS deployment config was deleted.** `fly.toml`, the keep-alive
  GitHub Actions workflow, and the `projects.config.entry.json` entry are gone.
  There is no hosting provider, no reverse proxy, no custom domain, no DNS record,
  and no scheduled ping job attached to this project any more.
- **Everything runs on localhost.** The serving port is **8000** everywhere — local
  uvicorn, Docker, docker-compose, and every example in the docs.
- **The dataset is committed.** `data/raw/hour.csv` (17,379 rows, 1.1 MB) is in git,
  so a fresh clone trains, tests, and serves with **zero network access**.
  `scripts/download_data.py` still exists as a fallback and no-ops when the file is
  already present.
- **There are no credentials of any kind.** No API keys, no secrets, no environment
  variables you must set, no accounts to create, no `.env` file. CI needs no secrets
  either. The only optional env var is `PORT`, which defaults to 8000.
- **You never need to contact the previous owner to run any of this.** Everything
  required is in the repo. See the FAQ at the bottom.

## Your first 10 minutes

Run these from the repo root. Windows PowerShell first, macOS/Linux second.

**1. Clone it** (skip if you already have the folder). Success: the folder contains
`src/`, `tests/`, and `data/raw/hour.csv`.

```powershell
git clone <the repo URL you were given>
cd DriftGuard
```

On Windows, prefer a shallow path such as `C:\dev\DriftGuard`. A very deep folder can
trip the 260-character path limit while pip installs `statsmodels` — see
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#windows-long-path-failures-during-pip-install).

**2. Create the venv and install.** Python **3.12** is required. Success: pip finishes
with no resolver errors — all direct deps are pinned. `.venv/` is gitignored.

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

**3. Run the tests.**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```bash
.venv/bin/python -m pytest -q
```

Success: **19 passed**. On a clean clone with no internet, that verifies the whole
pipeline — data, model, API, drift, retraining gate.

**4. Start the API.**

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```

```bash
.venv/bin/python -m uvicorn src.app:app --port 8000
```

Success: the log line `model loaded from ...models\model.json (17 features)` followed
by `Uvicorn running on http://127.0.0.1:8000`.

**5. Open the interactive docs** at <http://127.0.0.1:8000/docs>. FastAPI generates
this for free from the Pydantic schemas. Success: you see `/health`, `/predict`,
`/predict/batch`, `/drift`, `/drift-report`.

**6. Send a prediction.** Use the "Try it out" button in `/docs` with the pre-filled
example, or from a second terminal:

```powershell
$body = '{"season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,"weathersit":1,"temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,"lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}'
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,"weathersit":1,"temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,"lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}'
```

Success: `predicted_cnt` around **420–485** (a 5pm working-day, warm, clear weather),
plus `model_name` `driftguard-demand` and a `latency_ms` in the low single digits.

**7. Open the drift report** at <http://127.0.0.1:8000/drift-report>. Success: a large
Evidently HTML page, per-column drift. The JSON summary behind it is at
<http://127.0.0.1:8000/drift>.

## What to read next, in order

| # | Document | Who it's for | Roughly |
|---|---|---|---|
| 1 | HANDOVER.md (you are here) | The new owner, before anything else | 10 min |
| 2 | [README.md](README.md) | Anyone landing on the repo — problem, decisions, real numbers, limitations | 10 min |
| 3 | [docs/UNDERSTANDING.md](docs/UNDERSTANDING.md) | You, when you want to know *how* and *why* each piece works | 40 min |
| 4 | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Running it locally, venv and Docker, plus troubleshooting | 15 min |
| 5 | [docs/API.md](docs/API.md) | Anyone calling the HTTP endpoints | 15 min |
| 6 | [docs/RUNBOOK.md](docs/RUNBOOK.md) | Operational tasks: retrain, promote, regenerate drift | 15 min |
| 7 | [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Rebuilding or extending it phase by phase | 25 min |
| 8 | [docs/GLOSSARY.md](docs/GLOSSARY.md) | ML/MLOps terms, dip in as needed | reference |
| 9 | [docs/AI_CONTEXT.md](docs/AI_CONTEXT.md) | Feeding an AI assistant exhaustive project context | reference |
| 10 | [CLAUDE.md](CLAUDE.md) | Project state and changelog for AI assistants | reference |

## Things that will surprise you

- **Run modules with `-m`, not by path.** `python -m src.train`, not
  `python src/train.py`. The modules use package-relative imports (`from src import
  data`); running by path breaks them. Same for `src.retrain`, `scripts.simulate_drift`,
  and `scripts.benchmark_latency`.
- **`mlflow.db` and `mlruns/` do not exist on a fresh clone.** They are gitignored and
  created the first time you run `python -m src.train`. The tests do not need them —
  they monkeypatch the tracking URI to a pytest `tmp_path`, which is why the suite is
  green on a clean clone.
- **The drift is engineered on purpose.** The dataset ends in 2012, so there is no live
  stream that could drift naturally. `scripts/simulate_drift.py:make_drifted_batch()`
  takes the real held-out test window and applies a documented shift (temp +0.25,
  atemp +0.25, hum −0.25, windspeed +0.20, and the five count-derived history features
  multiplied by 1.6). It is a demonstration of detection, not a discovery.
- **The API caller must supply the lag and rolling features.** All 17 fields are
  required on `POST /predict`, including `lag_1`, `lag_24`, `lag_168`, `roll_mean_24`
  and `roll_std_24`. A production system would compute those from recent history in a
  feature store; this project has no feature store because the data is historical.
  That is a stated limitation, not an oversight.
- **Retraining never auto-deploys, and that is deliberate.**
  `check_and_maybe_retrain()` always returns `"promoted": False`. It trains a candidate,
  registers a new MLflow version, and hands you a recommendation string; swapping the
  served model is a separate call, `promote(version)`. In the recorded demo the
  candidate scored test RMSE **46.81** against production's **50.94** — better, and
  still not promoted. `tests/test_retrain.py` asserts `models/model.json` is
  sha256-identical before and after a drift-triggered retrain.
- **Serving never imports Evidently.** `GET /drift` just reads the pre-computed
  `reports/drift_summary.json`. That is why the Docker image (740 MB) leaves mlflow
  and evidently out entirely.

## It's yours now

Change whatever you like — swap XGBoost for LightGBM, add a drift history store, build
a dashboard, put the API behind auth, add load testing. Several of those are already
listed as next steps in the README.

The few things worth keeping, because they are what make the project defensible:

- **Leak-free features.** `casual` and `registered` sum exactly to `cnt`, so they are
  dropped and never become features. Every engineered feature uses `shift()` over a
  gap-free hourly index, so nothing from the future leaks backwards.
- **The chronological split.** 70/15/15 with no shuffle — train 10,885 / val 2,332 /
  test 2,333. Shuffling a time series inflates your score and lies to you.
- **The naive-baseline gate.** `train()` raises `SystemExit` if the model fails to
  beat the best seasonal-naive baseline. A forecast that loses to "same hour last
  week" is not worth serving.
- **No auto-promote.** Keep the gate. An aggregate metric gain can hide a regression
  on an important slice, and a drift alarm may really be a broken upstream feed.
- **Hermetic tests.** Tests must not depend on local state like `mlflow.db`. That rule
  exists because the very first CI run went red for exactly that reason.

## Do I need anything from the previous owner?

No. Itemised:

| Do I need... | Answer |
|---|---|
| An account or login anywhere? | No. Nothing in this repo authenticates to anything. |
| An API key or secret? | No. There are zero secrets in the repo, and CI needs none. |
| Environment variables? | No. `PORT` is optional and defaults to 8000. |
| Access to the training data? | No. `data/raw/hour.csv` is committed; a fresh clone is self-contained. |
| The trained model? | No. `models/model.json` is committed, along with `models/reference.csv` and the drift report. |
| A domain, DNS record, or hosting account? | No. Cloud/VPS deployment was removed during the handover; this runs on localhost only. |
| Any running infrastructure? | No. There is no server, database, or scheduled job to inherit. MLflow is a local SQLite file you create yourself. |
