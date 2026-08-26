# DriftGuard Runbook

Task-oriented recipes for running and maintaining DriftGuard. Every recipe has the
same five parts: **When you do this**, **Command**, **Expected output**, **How to
verify it worked**, **How to undo it**.

Everything here runs on **localhost only**. The serving port is **8000** everywhere.
Nothing needs credentials, API keys, environment variables, or an account — there
are no secrets in this project. (Cloud/VPS deployment existed once and was removed
during the handover; ignore any older reference to it.)

Conventions used below:

- All commands run **from the repo root**.
- Windows PowerShell uses `.\.venv\Scripts\python.exe`; macOS/Linux uses
  `.venv/bin/python`. Where that is the only difference, both blocks are shown anyway
  so you can copy-paste either one.
- `src.train` / `src.retrain` / `src.data` **must** be run as modules (`-m src.train`),
  never as `python src/train.py` — they use package-relative imports.

Related docs: [DEPLOYMENT.md](DEPLOYMENT.md) (setup + Docker in depth),
[API.md](API.md) (endpoint reference), [UNDERSTANDING.md](UNDERSTANDING.md) (how it
all works), [GLOSSARY.md](GLOSSARY.md), [../HANDOVER.md](../HANDOVER.md).

---

## 1. Set up from a fresh clone

**When you do this:** first time on a new machine, or after deleting `.venv`.

**Command**

```powershell
git clone <repo-url>
cd DriftGuard
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
git clone <repo-url>
cd DriftGuard
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

**Expected output:** pip installs the pinned set from `requirements.txt` (numpy 2.5.0,
pandas 2.3.3, scikit-learn 1.9.0, xgboost 3.3.0, mlflow 3.14.0, evidently 0.7.21,
fastapi 0.139.0, uvicorn 0.49.0, pydantic 2.13.4, requests 2.34.2, ruff 0.15.20,
pytest 9.1.1, httpx 0.28.1) and ends with `Successfully installed ...`.

**How to verify it worked:** run the test suite (recipe 2) — 19 passed means the data,
the committed model, the API, drift and retraining all work. `data/raw/hour.csv` is
committed (1.1 MB), and `models/model.json` + `models/reference.csv` +
`reports/` are committed too, so **no data download and no training is needed** to get
a working service. `scripts/download_data.py` still exists as a fallback and no-ops
when the file is present.

**How to undo it:** delete `.venv/` (it is gitignored and holds nothing you need).

---

## 2. Run the test suite and read its output

**When you do this:** after any change, before every commit.

**Command**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```bash
.venv/bin/python -m pytest -q
```

**Expected output:** `19 passed` plus a block of third-party deprecation warnings
(starlette/httpx, numpy/evidently, litestar) that are noise from dependencies, not
from this code. Measured on the author's machine: **19 passed in 108.81s**. Two tests
train real XGBoost models and dominate that time — `test_smoke_train_produces_model_beating_naive`
(~11 s, a 40-tree hermetic run) and `test_drift_triggers_candidate_without_promoting`
(~30 s, a full candidate). The Evidently report test is also slow (~30 s).

**How to verify it worked:** the count is 19 — 5 data, 3 train, 5 API, 3 drift,
3 retrain. Anything less means collection failed; scroll up for the import error.

**How to undo it:** nothing to undo. The suite is hermetic: MLflow writes go to a
pytest `tmp_path`, and the drift/retrain tests pass `save_report=False,
save_summary=False`, so no tracked file is touched. `git status` should be unchanged
after a run.

---

## 3. Start and stop the API server

**When you do this:** to use `/predict`, `/drift`, or the Swagger UI locally.

**Command**

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```

```bash
.venv/bin/python -m uvicorn src.app:app --port 8000
```

**Expected output:** an app log line `model loaded from ...\models\model.json (17 features)`
followed by `Uvicorn running on http://127.0.0.1:8000`. Every request then logs as
`request method=POST path=/predict status=200 latency_ms=...`.

**How to verify it worked:**

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

```bash
curl -s http://127.0.0.1:8000/health
```

Expect `status: ok`, `model_loaded: true`, `model_name: driftguard-demand`,
`n_features: 17`. Swagger UI is at <http://127.0.0.1:8000/docs>.

**How to undo it:** Ctrl+C in the terminal. The server holds no state — the model is
loaded once at startup and nothing is written while it runs. `--reload` works for
development but restarts on every file save; plain `--port 8000` is the normal way.

---

## 4. Make a prediction from the command line

**When you do this:** to sanity-check the served model by hand.

**Command** (server from recipe 3 must be running)

```powershell
$body = @'
{"season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,
 "weathersit":1,"temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,
 "lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}
'@
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType application/json -Body $body
```

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
 "season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,
 "weathersit":1,"temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,
 "lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}'
```

**Expected output:** `{"predicted_cnt": <number>, "model_name": "driftguard-demand",
"latency_ms": <number>}`. That payload is a 5pm working-day, warm, good-weather hour
and returns roughly **420–485** depending on the model build.

**How to verify it worked:** the value is non-negative (predictions are clamped at 0)
and plausible. Send `"hr": 99` and you must get **422** — Pydantic bounds reject bad
payloads before the model sees them. All 17 fields are required; the caller supplies
the lag/rolling features because there is no feature store (see
[API.md](API.md)).

**How to undo it:** nothing — `/predict` is read-only.

---

## 5. Inspect the engineered dataset

**When you do this:** after touching `src/data.py`, or to see what the pipeline builds.

**Command**

```powershell
.\.venv\Scripts\python.exe -m src.data
```

```bash
.venv/bin/python -m src.data
```

**Expected output** (verbatim, this machine):

```
engineered rows: 15550  features: 17
feature columns: ['season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'lag_1', 'lag_24', 'lag_168', 'roll_mean_24', 'roll_std_24']
train n= 10885  2011-01-08 04:00:00 -> 2012-06-12 09:00:00
val   n=  2332  2012-06-12 10:00:00 -> 2012-09-17 13:00:00
test  n=  2333  2012-09-17 14:00:00 -> 2012-12-31 23:00:00
```

**What it means:** 17,379 raw rows become 15,550 engineered rows. The raw file is
missing 165 hours (0.94%), so rows are reindexed onto a gap-free hourly index before
shifting (making `shift(k)` a true k-hour lag), and every row that cannot be fully
populated — warm-up rows, gap-adjacent rows, synthetic gap rows — is dropped. The
split is 70/15/15 and strictly chronological: each block's date range starts exactly
where the previous one ends, with no overlap and no shuffle.

**How to verify it worked:** the three ranges are contiguous and increasing, and the
counts are 10,885 / 2,332 / 2,333.

**How to undo it:** nothing — read-only, writes no files.

---

## 6. Retrain the production model from scratch

**When you do this:** after changing features, hyperparameters, or the training data.

> **Warning:** this **overwrites `models/model.json`** (the served, committed model).
> It also creates/updates `mlflow.db` and `mlruns/` and **registers a new version** of
> `driftguard-demand`. Back up first — recipe 7.

**Command**

```powershell
.\.venv\Scripts\python.exe -m src.train
```

```bash
.venv/bin/python -m src.train
```

**Expected output:** an MLflow run id and best iteration, then the metric block —
`XGBoost test: RMSE=... MAE=... MAPE=...% R2=...`, both naive baselines, and a verdict
line `=> XGBoost BEATS the best seasonal-naive baseline (... vs ...)`. The committed
model measured **RMSE 50.94 / MAE 31.87 / MAPE 27.1% / R² 0.943** against naive
previous-day 130.89 and previous-week 107.22; training is seeded (`random_state=42`)
so a re-run on the same data should land close to that.

**The gate:** if the model does **not** beat the best naive baseline, `train()` raises
`SystemExit` and the command **exits non-zero**. That is deliberate — a model worse
than "same hour last week" is not worth shipping. Do not work around it; find out why.

**How to verify it worked:** `git status` shows `models/model.json` modified; re-run
pytest (recipe 2) — `test_saved_model_loads_and_predicts_reasonably` re-checks the
saved model against the baseline; then restart the server and make a prediction
(recipes 3–4), because the model is loaded once at startup.

**How to undo it:** `git checkout -- models/model.json` (recipe 7). The MLflow run and
registered version stay behind; they are gitignored local files and harmless.

---

## 7. Back up and restore `models/model.json`

**When you do this:** before any command that writes the served model (recipes 6, 11).

**Command**

```powershell
Copy-Item models\model.json models\model.json.bak
Get-FileHash models\model.json -Algorithm SHA256
```

```bash
cp models/model.json models/model.json.bak
shasum -a 256 models/model.json
```

**Expected output:** the copy is silent; the hash command prints a sha256 — write it
down, it is the same check `tests/test_retrain.py` uses to prove the served model was
not modified.

**How to verify it worked:** `models/model.json.bak` exists and its hash matches.

**How to undo it / restore:** the simplest restore is git, because the model is
committed:

```powershell
git checkout -- models/model.json
Remove-Item models\model.json.bak
```

```bash
git checkout -- models/model.json
rm models/model.json.bak
```

Restoring from the backup file instead (`Copy-Item models\model.json.bak models\model.json`
/ `cp models/model.json.bak models/model.json`) works too. Delete the `.bak` when done —
it is untracked but **not** gitignored, so it will show up in `git status` and can be
committed by accident.

---

## 8. Regenerate the drift report and summary

**When you do this:** after promoting a model, after rebuilding the reference, or to
refresh what `/drift` and `/drift-report` serve.

**Command**

```powershell
.\.venv\Scripts\python.exe -m scripts.simulate_drift
```

```bash
.venv/bin/python -m scripts.simulate_drift
```

**Expected output:**

```
drift_share=0.722  dataset_drift=True  drifted=13/18  prediction_drift=True
methods used: ['Jensen-Shannon distance', 'Wasserstein distance (normed)']
HTML report: ...\reports\drift_report.html
```

**What `drift_share` means:** the fraction of the **18 compared columns** (17 features
plus the model's `prediction` column) whose per-column distance is at or above
Evidently's per-column threshold of **0.1**. Evidently picks the test by column type
and batch size; at this project's sizes (n ≈ 2,000–2,333) that is Wasserstein distance
(normed) for numerical columns and Jensen-Shannon distance for categorical ones. The
dataset-level flag fires when `drift_share >= 0.5` (`DRIFT_SHARE_THRESHOLD`, recipe 14).
Calibration: an in-distribution batch scores **0.000** (no false alarm), the simulated
drifted batch scores **0.722** (13/18). The drift is engineered, not natural — the
dataset is 2011–2012 with no live stream, so `make_drifted_batch()` shifts the real
held-out test window by a documented amount (temp +0.25, atemp +0.25, hum −0.25,
windspeed +0.20, all clipped to [0,1], and the five count-derived history features
multiplied by 1.6).

**How to verify it worked:** `reports/drift_summary.json` and
`reports/drift_report.html` have new timestamps; `GET /drift` returns the new numbers
(restart is not needed — the endpoint reads the file per request); `/drift-report`
renders the HTML.

**How to undo it:** `git checkout -- reports/` — both files are committed.

---

## 9. Rebuild the drift reference set after retraining

**When you do this:** immediately after `src.train` or a `promote()`, and after any
change to `src/data.py`.

**Command**

```powershell
.\.venv\Scripts\python.exe -c "from src.drift import build_reference; build_reference(save=True)"
```

```bash
.venv/bin/python -c "from src.drift import build_reference; build_reference(save=True)"
```

**Expected output:** none — it silently rewrites `models/reference.csv` (~1.3 MB).
There is also `python -m src.drift`, which rebuilds the reference and then prints a
self-check like `self-check drift_share=0.000 dataset_drift=False` — but be aware it
**overwrites `reports/drift_summary.json`** with that self-check result, so follow it
with recipe 8 to put the real summary back.

**Why a stale reference makes drift results meaningless:** the reference is the
*training* feature distribution **plus the served model's predictions on it**. Compare
a new model's predictions against an old model's prediction column and the
`prediction` drift signal measures the model swap, not the data — it will flag drift
that does not exist, or mask drift that does. The 17 feature columns only go stale if
the data or feature engineering changes; the prediction column goes stale on **every**
model change.

**How to verify it worked:** `git status` shows `models/reference.csv` modified, then
re-run recipe 8 and check that the in-distribution control still scores ~0.000 (recipe
2 covers this: `test_in_distribution_no_flag`).

**How to undo it:** `git checkout -- models/reference.csv reports/drift_summary.json`.

---

## 10. Run the full drift → gated candidate demo

**When you do this:** to demonstrate the retraining story end to end, or to see what a
real drift alarm would produce.

**Command**

```powershell
.\.venv\Scripts\python.exe -m src.retrain
```

```bash
.venv/bin/python -m src.retrain
```

**Expected output:**

```
DRIFT (share=0.722) -> candidate trained.
Candidate v<N> test RMSE 46.81 vs production 50.94. Review the drift report and promote if the gain holds across slices.
Served model UNCHANGED. To promote: python -c "from src.retrain import promote; print(promote(<N>))"
```

**How to read the recommendation:** the candidate is trained on train+val (a larger,
fresher window; the last 10% of it is held out only for early stopping so the test set
stays untouched) and scored on the same held-out test set as production, so the two
RMSEs are comparable. If the candidate improves RMSE you get the "review and promote if
the gain holds across slices" wording; if it does not, you get *"Candidate does NOT
improve RMSE — do not promote; investigate the drift."* Either way `promoted` is
**always False** — an aggregate gain can hide a regression on an important slice, and
the drift may be a broken upstream feed rather than a real shift.

**Side effects:** writes `reports/drift_report.html` + `reports/drift_summary.json`,
creates an MLflow run, and registers a **new** `driftguard-demand` version. It does not
touch `models/model.json`.

**How to verify it worked:** the sha256 of `models/model.json` is unchanged (recipe 7),
and the new version appears in the MLflow UI (recipe 13).

**How to undo it:** `git checkout -- reports/`. The registered candidate version is
local-only and harmless; to wipe MLflow history entirely, delete `mlflow.db` and
`mlruns/` (both gitignored, both regenerated by the next training run).

---

## 11. Promote a candidate to production

**When you do this:** only after you have reviewed a candidate and decided to ship it.
This is the deliberate human step the whole design exists to protect.

**Checks to run first**

1. Back up the current model — recipe 7 (and note its sha256).
2. Compare metrics: the candidate RMSE from recipe 10 against production, which you can
   re-measure with
   `.\.venv\Scripts\python.exe -c "from src.retrain import production_metrics; print(production_metrics())"`
   (`.venv/bin/python -c "..."` on macOS/Linux).
3. Look at the drift report (`/drift-report`) and decide whether the drift is a real
   shift or a data-quality bug.

**Command**

```powershell
.\.venv\Scripts\python.exe -c "from src.retrain import promote; print(promote(2))"
```

```bash
.venv/bin/python -c "from src.retrain import promote; print(promote(2))"
```

(Replace `2` with the version number from recipe 10.)

**Expected output:** `Promoted driftguard-demand v2 -> ...\models\model.json`.

**What it changes:** exactly one thing — it loads `models:/driftguard-demand/<version>`
from the local MLflow registry and saves it over `models/model.json`. The registry, the
drift reference, and the drift report are untouched.

**How to verify it worked:** the sha256 of `models/model.json` changed; re-run pytest
(recipe 2) — `test_saved_model_loads_and_predicts_reasonably` fails if the promoted
model does not beat the naive baseline; restart the server and re-run a prediction
(recipes 3–4). Then rebuild the reference (recipe 9) and regenerate the drift report
(recipe 8), because both now describe the old model.

**How to undo it:** recipe 12.

---

## 12. Roll back the served model after a bad promotion

**When you do this:** the promoted model is worse in production, or a test failed after
a promote.

**Command**

```powershell
git checkout -- models/model.json
```

```bash
git checkout -- models/model.json
```

If you had already committed the bad model, promote the previous registry version
instead: `python -c "from src.retrain import promote; print(promote(1))"`, or restore
from the `.bak` file from recipe 7.

**Expected output:** git is silent on success.

**How to verify it worked:** the sha256 matches the value you recorded in recipe 7;
pytest is green; **restart the server** (recipe 3) — a running process keeps the old
model in memory because it is loaded once at startup — and re-run a prediction.

**How to undo it:** re-promote the candidate (recipe 11). If you rebuilt the reference
or the drift report for the bad model, also run `git checkout -- models/reference.csv
reports/` to get back to a consistent set.

---

## 13. Browse MLflow runs and the model registry

**When you do this:** to compare runs, read logged params/metrics, or find a candidate
version number.

**Command**

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Expected output:** MLflow serves on <http://127.0.0.1:5000>. The experiment is
`driftguard`; the registered model is `driftguard-demand`. Candidate runs are named
`retrain-candidate` and tagged `stage=candidate`.

**How to verify it worked:** the UI lists your runs with `test_rmse`, `test_mae`,
`test_mape`, `test_r2` and the baseline metrics. **A fresh clone has no `mlflow.db` and
no `mlruns/`** — they are gitignored and created by the first `python -m src.train`, so
until you train something the UI is legitimately empty. That is not a bug.

**How to undo it:** Ctrl+C to stop the UI. Deleting `mlflow.db` and `mlruns/` resets all
tracking history and the registry; nothing committed depends on them (the tests build
their own throwaway registries).

---

## 14. Change the drift threshold

**When you do this:** the drift gate is too twitchy, or too quiet, for your data.

**Command** — the no-edit option is to pass it per call:

```powershell
.\.venv\Scripts\python.exe -c "from src import drift; from scripts.simulate_drift import make_drifted_batch; print(drift.compute_drift(make_drifted_batch(), threshold=0.3, save_report=False, save_summary=False)['dataset_drift'])"
```

```bash
.venv/bin/python -c "from src import drift; from scripts.simulate_drift import make_drifted_batch; print(drift.compute_drift(make_drifted_batch(), threshold=0.3, save_report=False, save_summary=False)['dataset_drift'])"
```

To change the default, edit one line in `src/drift.py`:

```python
DRIFT_SHARE_THRESHOLD = 0.5  # flag dataset drift when >= this share of columns drift
```

`check_and_maybe_retrain()` defaults to the same constant, so changing it changes the
retraining gate too.

**Expected output:** `True` / `False` for that batch at that threshold.

**What you are trading off:** **lower** threshold → drift flags when fewer of the 18
columns move: more sensitive, catches a shift confined to a couple of important
features, but more false alarms and more candidate retrains. **Higher** → only a broad,
whole-dataset shift flags: quiet and cheap, but a real shift in a few high-signal
columns slips through. This is *not* the per-column threshold — that is Evidently's own
0.1 on the distance metric and is not configured here.

**How to verify it worked:** re-run pytest. The drift tests assert against
`drift.DRIFT_SHARE_THRESHOLD` itself, and the measured calibration is 0.000
in-distribution and 0.722 drifted, so any value in **(0, 0.722]** keeps both tests
green; outside that range the suite tells you immediately.

**How to undo it:** `git checkout -- src/drift.py`.

---

## 15. Benchmark latency

**When you do this:** after changing the model or the serving path, to check you did not
make inference dramatically slower.

**Command** (the `--http` run needs the server from recipe 3)

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_latency --n 2000
.\.venv\Scripts\python.exe -m scripts.benchmark_latency --n 1000 --http http://127.0.0.1:8000/predict
```

```bash
.venv/bin/python -m scripts.benchmark_latency --n 2000
.venv/bin/python -m scripts.benchmark_latency --n 1000 --http http://127.0.0.1:8000/predict
```

**Expected output:** one line per path, e.g.
`[model-only] n=2000  p50=...ms  p95=...ms  p99=...ms  mean=...ms  max=...ms`, and the
same shape for `[http /predict]`. Reference numbers measured on an Intel i5 11th-gen,
16 GB, CPU-only, single row: **model-only p50 1.64 / p95 2.57 / p99 3.68 ms** (3,000
iterations) and **HTTP `POST /predict` p50 12.3 / p95 28.7 / p99 38.1 ms** (1,000
iterations). In-container it measured ~5 ms. The HTTP run is capped at 1,000 iterations
regardless of `--n`.

**How to verify it worked:** the numbers are in the same order of magnitude as above on
comparable hardware. These are **sequential single requests — not a load test**; there
are no concurrency or throughput numbers for this project.

**How to undo it:** nothing — the benchmark writes no files.

---

## 16. Build and run the Docker image

**When you do this:** to run the service the way it would ship, or to check the image
still builds (CI does this on every push).

**Command**

```powershell
docker compose up --build          # http://localhost:8000
```

or, without compose:

```powershell
docker build -t driftguard .
docker run --rm -p 8000:8000 driftguard
```

(Identical on macOS/Linux.)

**Expected output:** a build, then the same uvicorn startup lines as recipe 3, bound to
port 8000 in the container and mapped to host 8000. The image measures **740 MB** —
`requirements-serve.txt` pins `xgboost-cpu==3.3.0` instead of the regular wheel, which
drags ~400 MB of nvidia/nccl CUDA libraries a CPU-only container can never use (the
first build was 1.73 GB). The image excludes mlflow and evidently entirely: serving
never runs Evidently, `/drift` just reads the pre-computed JSON.

**Rebuilding after changing a baked artifact:** the Dockerfile `COPY`s `src/`,
`models/model.json`, `reports/drift_report.html` and `reports/drift_summary.json` at
**build** time. A running container keeps serving the old copies, so after a retrain,
a promote, or a drift regeneration you must rebuild: `docker compose up --build` (or
`docker build -t driftguard .` again).

**How to verify it worked:** `curl http://localhost:8000/health` returns
`model_loaded: true`; `/drift` returns the summary you expect; the container's own
HEALTHCHECK flips to `healthy` in `docker ps` within about half a minute.

**How to undo it:** Ctrl+C, then `docker compose down`. Remove images with
`docker rmi driftguard:local` (compose) or `docker rmi driftguard`.

---

## 17. Lint before committing

**When you do this:** before every commit — CI runs `ruff check .` and a failure blocks
the whole pipeline.

**Command**

```powershell
.\.venv\Scripts\python.exe -m ruff check .
```

```bash
.venv/bin/python -m ruff check .
```

**Expected output:** `All checks passed!`

**How to verify it worked:** exit code 0 and that message. There is no ruff config file
in the repo, so ruff runs on its defaults.

> **Do not run `ruff format .`** casually. It is not part of CI, and on the current code
> it would rewrite 11 of 18 files (the hand-packed dict literals in `src/schemas.py`,
> `src/train.py`, `src/retrain.py` and the tests), producing a huge unrelated diff. Use
> `ruff format --diff .` if you want to *see* what it would do; only run the real thing
> if you deliberately intend a repo-wide reformat.

**How to undo it:** `ruff check` changes nothing. If you did run a formatter,
`git checkout -- .` discards it.

---

## 18. "Something looks wrong" — triage

**When you do this:** any unexpected behaviour, before changing code.

**Command** — work down this table; every check is read-only.

| Symptom | First check | Likely cause and fix |
|---|---|---|
| **Model won't load** (server crashes at startup, `/health` unreachable) | Does `models/model.json` exist and is it ~1.5 MB? | It was overwritten or truncated by an interrupted `src.train` / `promote`. Restore with `git checkout -- models/model.json` (recipe 12), then restart the server. |
| **`ModuleNotFoundError: src`** | Did you run `python src/train.py`? | Run it as a module: `python -m src.train`. These modules use package-relative imports and must be launched from the repo root. |
| **Predictions look implausible** (always ~0, or wildly large) | Echo the payload you sent. | The lag/rolling fields carry most of the signal and the caller supplies them — a payload with `lag_*` and `roll_*` at 0 predicts near-nothing regardless of the calendar fields. Compare against the known-good payload in recipe 4 (≈420–485). Also confirm `weathersit`/`season` use the dataset's 1-based codes. |
| **Predictions changed unexpectedly** | `Get-FileHash models\model.json -Algorithm SHA256` / `shasum -a 256 models/model.json` | Someone retrained or promoted. `git status` will show `models/model.json` modified; roll back with recipe 12 if that was not intended. |
| **Docker container serves stale predictions** | When was the image built? | Artifacts are baked at build time. Rebuild — recipe 16. |
| **Drift always flags** | Is `models/reference.csv` current for the served model? | A stale reference is the usual cause — the `prediction` column belongs to an older model. Rebuild it (recipe 9), then regenerate the report (recipe 8). |
| **Drift never flags** | What batch are you feeding it? | `make_indistribution_batch()` is the control and *should* score 0.000. Use `make_drifted_batch()` for the positive case (0.722). If a genuinely shifted batch still does not flag, the threshold may be too high — recipe 14. |
| **`/drift` shows numbers you did not expect** | Compare `reports/drift_summary.json` on disk. | `python -m src.drift` overwrites the summary with its self-check (~0.000). Re-run recipe 8. |
| **Tests suddenly fail** | Which test? Run `pytest -q --durations=5` and read the first failure only. | `test_saved_model_loads_and_predicts_reasonably` → the served model was replaced with a worse one (recipe 12). `test_no_drift_no_trigger` / `test_drift_triggers_candidate_without_promoting` → `models/reference.csv` or the drift threshold changed. Data tests → `src/data.py` or `data/raw/hour.csv` changed. If everything fails at collection, the venv is broken — recipe 1. |

**Expected output:** one of the rows matches; if none do, `git status` and `git diff`
against a clean tree usually explain it in one line.

**How to verify it worked:** the failing command now succeeds, and `pytest -q` is
19 passed.

**How to undo it:** every check above is read-only. The fixes are the undo steps of the
recipe they point at.

---

## Maintenance checklist

**After changing features (`src/data.py`):**

1. `python -m src.data` — confirm row counts and split ranges (recipe 5).
2. `python -m pytest -q` — the data tests hand-check lags and rolling windows.
3. `python -m src.train` — the model must be retrained; the feature list changed.
4. Rebuild the reference (recipe 9), then regenerate the drift report (recipe 8).
5. Update `src/schemas.py` if the request fields changed, and re-check `/docs`.
6. Rebuild the Docker image (recipe 16).

**After changing the model (`src/train.py`, hyperparameters, or a promote):**

1. Confirm it beats the naive baseline — `src.train` enforces this and exits non-zero
   if not.
2. `python -m pytest -q`.
3. Rebuild the reference (recipe 9) — the prediction column is now stale.
4. Regenerate the drift report (recipe 8).
5. Re-benchmark (recipe 15) if the tree count changed a lot.
6. Rebuild the Docker image (recipe 16).

**After changing serving code (`src/app.py`, `src/schemas.py`):**

1. `python -m pytest -q` — the API tests cover health, predict, batch, 422s and drift.
2. `ruff check .` (recipe 17).
3. Start the server, hit `/health` and `/docs`, make a prediction (recipes 3–4).
4. Rebuild the Docker image (recipe 16).

---

## What is safe to delete, and what is not

| Path | Safe to delete? | How it comes back |
|---|---|---|
| `.venv/` | Yes | Recipe 1 (needs network for pip). |
| `mlflow.db` | Yes | Recreated by the next `python -m src.train`. History is lost. |
| `mlruns/` | Yes | Same as above. |
| `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` | Yes | Regenerated automatically. |
| `models/model.json.bak` (yours) | Yes | It is a manual backup; delete it once restored. |
| `reports/drift_report.html` | Yes | Recipe 8. Until then `/drift-report` returns 404 (by design). |
| `reports/drift_summary.json` | Yes | Recipe 8. Until then `/drift` returns `status: no_report` (still HTTP 200). |
| `models/reference.csv` | Yes, but | Rebuilt automatically on the next drift run, or via recipe 9 — it needs a working `models/model.json` to regenerate. |
| `models/model.json` | **No** | Only `git checkout` or a full `python -m src.train` brings it back; without it the API cannot start at all. |
| `data/raw/hour.csv` | **No** | Committed on purpose so a fresh clone works offline. `scripts/download_data.py` can refetch it, but that needs network access to UCI. |
| `src/`, `tests/`, `conftest.py` | **No** | The project. |
| `requirements.txt`, `requirements-serve.txt` | **No** | Pinned versions; the whole environment is reproducible from them. |
| `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | **No** | The image build and the only CI workflow. |
