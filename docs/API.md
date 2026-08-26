# DriftGuard HTTP API

Reference for the FastAPI service defined in [`src/app.py`](../src/app.py), with the
request/response models in [`src/schemas.py`](../src/schemas.py).

The service runs **on localhost only**. There is no hosted instance, no account, no
API key, no environment variable to set, and no secret of any kind. (Cloud deployment
existed at one point and was removed during the handover.) Clone the repo, install the
dependencies, start the server, and everything below works with no network access —
`data/raw/hour.csv`, `models/model.json`, and the drift report are all committed.

See also: [DEPLOYMENT.md](DEPLOYMENT.md) for install and Docker details,
[RUNBOOK.md](RUNBOOK.md) for retraining and drift operations,
[UNDERSTANDING.md](UNDERSTANDING.md) for how the model and features actually work,
[GLOSSARY.md](GLOSSARY.md) for the ML terms.

---

## Base URL

```
http://127.0.0.1:8000
```

Start the server from the repo root:

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```

```bash
# macOS / Linux
.venv/bin/python -m uvicorn src.app:app --port 8000
```

Or via Docker (same port):

```powershell
docker compose up --build      # http://localhost:8000
```

The model is loaded **once at startup** by a FastAPI `lifespan` handler, so the first
request is not slower than the rest.

### Interactive docs, for free

FastAPI generates these; you do not have to keep this file in sync to use them.

| URL | What it is |
|---|---|
| <http://127.0.0.1:8000/docs> | Swagger UI — click "Try it out" and fire real requests from the browser |
| <http://127.0.0.1:8000/openapi.json> | The raw OpenAPI schema (feed it to a client generator) |

The Swagger UI is the fastest way to sanity-check that the service is alive and that
your payload validates.

---

## Endpoint summary

| Method | Path | Purpose | Success |
|---|---|---|---|
| GET | `/health` | Is the service up and is the model loaded? | 200 |
| POST | `/predict` | One feature vector in, one predicted hourly count out | 200 |
| POST | `/predict/batch` | Many feature vectors in, many predictions out | 200 |
| GET | `/drift` | Latest pre-computed drift summary as JSON | 200 (always) |
| GET | `/drift-report` | The full Evidently HTML report | 200, or 404 if not generated |
| GET | `/docs` | Swagger UI (FastAPI built-in) | 200 |
| GET | `/openapi.json` | OpenAPI schema (FastAPI built-in) | 200 |

There are no other routes.

---

## GET /health

**Purpose.** Liveness plus a check that the XGBoost model actually deserialised at
startup. Use it as a container/health-check target.

**Request.** No body, no parameters.

**Response** (`HealthResponse`):

| Field | Type | Meaning |
|---|---|---|
| `status` | string | `"ok"` when the model is loaded, `"degraded"` when it is not |
| `model_loaded` | boolean | Whether `app.state.model` is populated |
| `model_name` | string | Always `"driftguard-demand"` (the MLflow registered model name) |
| `n_features` | integer | Number of features the model expects — `17` |

**Status codes.** `200` always. The failure signal is in the body (`status`,
`model_loaded`), not the status code. If the model file were missing entirely, startup
itself would fail and the server would not accept connections.

**Example**

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "driftguard-demand",
  "n_features": 17
}
```

---

## POST /predict

**Purpose.** Predict the total bike rentals (`cnt`) for **one** hour, given that hour's
feature vector.

**Request body** (`PredictionRequest`). All **17 fields are required** — there are no
defaults and no optional fields. See the [feature field reference](#feature-field-reference)
below for every bound and meaning.

**Response** (`PredictionResponse`):

| Field | Type | Meaning |
|---|---|---|
| `predicted_cnt` | float | Predicted rentals for that hour, rounded to 2 decimals, clamped at `0` (demand cannot be negative) |
| `model_name` | string | `"driftguard-demand"` |
| `latency_ms` | float | Milliseconds spent inside the handler, rounded to 3 decimals — see [Response headers and timing](#response-headers-and-timing) |

**Status codes.**

| Code | When |
|---|---|
| 200 | Valid payload |
| 422 | Any field missing, out of range, or of the wrong type — see [Errors](#errors) |

**Example**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0,
    "weekday": 1, "workingday": 1, "weathersit": 1,
    "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.19,
    "lag_1": 300.0, "lag_24": 420.0, "lag_168": 400.0,
    "roll_mean_24": 210.5, "roll_std_24": 150.2
  }'
```

Response (this is the real output from the committed `models/model.json`):

```json
{
  "predicted_cnt": 484.91,
  "model_name": "driftguard-demand",
  "latency_ms": 53.686
}
```

That payload is a 5pm working-day September rush hour in warm, clear weather, so a
prediction in the mid-400s is the sane answer. The `latency_ms` above came from a
cold first call; steady-state numbers are in
[Response headers and timing](#response-headers-and-timing).

---

## POST /predict/batch

**Purpose.** Score many hours in one HTTP round-trip. This is a convenience wrapper —
it does one vectorised `model.predict` over the whole batch rather than looping.

**Request body** (`BatchPredictionRequest`):

| Field | Type | Constraint |
|---|---|---|
| `items` | array of `PredictionRequest` | `min_length=1` — an empty array is a 422 |

Each element of `items` is exactly the `/predict` body.

**Response** (`BatchPredictionResponse`):

| Field | Type | Meaning |
|---|---|---|
| `predictions` | array of float | One prediction per input item, **in the same order**, each rounded to 2 decimals and clamped at 0 |
| `count` | integer | `len(predictions)` — a cheap check that nothing was dropped |
| `latency_ms` | float | Milliseconds for the whole batch (not per item) |

**Status codes.**

| Code | When |
|---|---|
| 200 | Valid payload |
| 422 | `items` missing or empty, or **any** item fails validation (the whole request is rejected, not just the bad row) |

**Example**

```bash
curl -s -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"items": [
    {"season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,"weathersit":1,
     "temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,
     "lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2},
    {"season":3,"yr":1,"mnth":9,"hr":3,"holiday":0,"weekday":1,"workingday":1,"weathersit":1,
     "temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,
     "lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}
  ]}'
```

Real response:

```json
{
  "predictions": [484.91, 434.14],
  "count": 2,
  "latency_ms": 23.066
}
```

Note that the second row only changed `hr` from 17 to 3 while leaving the history
features at rush-hour levels — a physically inconsistent combination — which is why the
3am prediction is not much lower. The model believes the lags. Garbage lags, garbage
prediction.

---

## GET /drift

**Purpose.** Serve the **most recent pre-computed** drift summary. This endpoint does
**not** run Evidently. It reads `reports/drift_summary.json` off disk, which is why the
serving container ships without evidently or mlflow installed at all. Drift is computed
offline by `scripts/simulate_drift.py` or `src/retrain.py` (see [RUNBOOK.md](RUNBOOK.md)).

**Request.** No body, no parameters.

**Response.** The JSON file as-is, plus an injected `"report_url": "/drift-report"` key.
The main keys:

| Field | Type | Meaning |
|---|---|---|
| `n_current` | integer | Rows in the batch that was analysed |
| `n_reference` | integer | Rows in the reference (training) distribution |
| `n_columns` | integer | Columns compared — `18` (17 features + the `prediction` column) |
| `drift_share` | float | Fraction of columns flagged as drifted |
| `n_drifted_columns` | integer | Count of drifted columns |
| `threshold` | float | Dataset-level threshold, `0.5` |
| `dataset_drift` | boolean | `drift_share >= threshold` |
| `prediction_drift` | object | `{drifted, method, score, threshold}` for the `prediction` column alone |
| `drifted_columns` | array of string | Names of the flagged columns |
| `methods_used` | array of string | Statistical tests Evidently auto-selected |
| `report_path` | string | Where the HTML report was written on the generating machine |
| `per_column` | object | Per-column `{method, score, threshold, drifted}` for all 18 columns |
| `report_url` | string | Always `"/drift-report"` |

**Status codes.** `200` **always**. If no summary has ever been generated it still
returns 200, with a different body:

```json
{
  "status": "no_report",
  "message": "No drift computed yet. Run scripts/simulate_drift.py.",
  "report_url": "/drift-report"
}
```

So check for the `status` key before assuming `drift_share` exists.

**Example**

```bash
curl -s http://127.0.0.1:8000/drift
```

Real response, abridged (`per_column` has all 18 entries):

```json
{
  "n_current": 2333,
  "n_reference": 10885,
  "n_columns": 18,
  "drift_share": 0.7222222222222222,
  "n_drifted_columns": 13,
  "threshold": 0.5,
  "dataset_drift": true,
  "prediction_drift": {
    "drifted": true,
    "method": "Wasserstein distance (normed)",
    "score": 0.9612465087913903,
    "threshold": 0.1
  },
  "drifted_columns": ["temp", "atemp", "hum", "windspeed", "lag_1", "lag_24",
                      "lag_168", "roll_mean_24", "roll_std_24", "prediction",
                      "season", "yr", "mnth"],
  "methods_used": ["Jensen-Shannon distance", "Wasserstein distance (normed)"],
  "per_column": {
    "temp": {"method": "Wasserstein distance (normed)", "score": 0.9397102977067533,
             "threshold": 0.1, "drifted": true},
    "hr":   {"method": "Jensen-Shannon distance", "score": 0.005778015204201906,
             "threshold": 0.1, "drifted": false}
  },
  "report_url": "/drift-report"
}
```

The committed summary describes the **simulated** drift batch: the dataset is
2011–2012 with no live stream, so `scripts/simulate_drift.py` engineers a shifted
batch on purpose. The control run (an in-distribution batch) gives `drift_share`
**0.000** with no flag. Details in [UNDERSTANDING.md](UNDERSTANDING.md).

---

## GET /drift-report

**Purpose.** Serve the full Evidently HTML report — per-column distribution plots,
reference vs current — as a static page. Open it in a browser, not in a JSON client.

**Request.** No body, no parameters.

**Response.** `text/html`, the contents of `reports/drift_report.html` (about 4.5 MB;
it inlines its own plots, so it is a slow-ish load and that is normal).

**Status codes.**

| Code | When |
|---|---|
| 200 | `reports/drift_report.html` exists — it is committed, so this is the default |
| 404 | The file is absent; body is `{"status": "no_report", "message": "Run scripts/simulate_drift.py first."}` |

**Example**

```bash
curl -sI http://127.0.0.1:8000/drift-report | head -3
```

Or just open <http://127.0.0.1:8000/drift-report> in a browser.

---

## Feature field reference

Every field is required on every prediction request. Bounds are enforced by Pydantic v2
`Field(...)` constraints in [`src/schemas.py`](../src/schemas.py) — violating one gives a
422 with the offending field named, and the request never reaches the model.

The field names, and their order in the model matrix, come from `src/data.py:FEATURES`.

### Calendar (8 fields, integers)

| Field | Type | Allowed | Meaning | Example |
|---|---|---|---|---|
| `season` | int | 1–4 | 1 = winter, 2 = spring, 3 = summer, 4 = fall | `3` |
| `yr` | int | ≥ 0 | Year index in the source dataset: 0 = 2011, 1 = 2012 | `1` |
| `mnth` | int | 1–12 | Month, 1 = January | `9` |
| `hr` | int | 0–23 | Hour of day, 0 = midnight, 17 = 5pm | `17` |
| `holiday` | int | 0–1 | 1 if the day is a public holiday | `0` |
| `weekday` | int | 0–6 | Day of week as encoded in the UCI dataset, 0 = Sunday through 6 = Saturday | `1` |
| `workingday` | int | 0–1 | 1 if it is neither a weekend nor a holiday | `1` |
| `weathersit` | int | 1–4 | 1 = clear/partly cloudy, 2 = mist/cloudy, 3 = light snow or light rain, 4 = heavy rain/ice/snow/fog | `1` |

`yr` has no upper bound in the schema, but the model only ever saw 0 and 1. Passing
`yr: 5` validates and returns a number; that number is an extrapolation with no training
support behind it.

### Weather (4 fields, floats)

These are **dataset-normalised to roughly [0, 1]** — they are **not** degrees Celsius,
not percent, not km/h. The schema only enforces `ge=0`; values above 1 will validate but
are outside anything the model was trained on.

| Field | Type | Allowed | Meaning | Example |
|---|---|---|---|---|
| `temp` | float | ≥ 0 (dataset range ~0–1) | Normalised air temperature | `0.62` |
| `atemp` | float | ≥ 0 (dataset range ~0–1) | Normalised "feels like" temperature | `0.60` |
| `hum` | float | ≥ 0 (dataset range ~0–1) | Normalised relative humidity | `0.55` |
| `windspeed` | float | ≥ 0 (dataset range ~0–1) | Normalised wind speed | `0.19` |

The UCI dataset ships these already scaled; DriftGuard does not rescale them, and it does
not convert real-world units for you. If you have °C, you must map it into the same
normalised space yourself or the prediction is meaningless.

### History: lags and rolling stats (5 fields, floats)

These are raw rental counts, not normalised.

| Field | Type | Allowed | Meaning | Example |
|---|---|---|---|---|
| `lag_1` | float | ≥ 0 | `cnt` one hour ago | `300.0` |
| `lag_24` | float | ≥ 0 | `cnt` at the same hour yesterday | `420.0` |
| `lag_168` | float | ≥ 0 | `cnt` at the same hour last week (168 h = 7 days) | `400.0` |
| `roll_mean_24` | float | ≥ 0 | Mean of `cnt` over the previous 24 hours, **current hour excluded** | `210.5` |
| `roll_std_24` | float | ≥ 0 | Standard deviation of `cnt` over the same previous-24-hour window | `150.2` |

---

## You must supply the history features yourself

**There is no feature store.** The API will not look up your recent counts, because it
has no store of them and no notion of "now" — the training data is historical
(2011–2012). The caller owns the lag and rolling features, and they are the strongest
signals the model has. Get them wrong and the prediction is confidently wrong.

To compute them for a target hour `t`, from your own history of hourly counts:

| Field | How to compute |
|---|---|
| `lag_1` | the count at hour `t - 1` |
| `lag_24` | the count at hour `t - 24` (same hour yesterday) |
| `lag_168` | the count at hour `t - 168` (same hour last week) |
| `roll_mean_24` | mean of the counts at hours `t-24 … t-1` (24 values, `t` itself excluded) |
| `roll_std_24` | standard deviation of that same 24-value window |

Two things that matter:

1. **Index by clock hour, not by row position.** "24 rows back" is only "24 hours back"
   if your history has no missing hours. The raw UCI file is missing 165 hours (0.94%),
   and `src/data.py` handles that by reindexing onto a gap-free hourly `DatetimeIndex`
   *before* shifting, then dropping rows it cannot fully populate. Do the same, or your
   lags silently mean something else.
2. **Exclude the current hour** from the rolling window. Including `cnt` at time `t`
   would leak the answer into the features — training does `shift(1)` before
   `rolling(24, min_periods=24)` precisely to avoid this.

You need at least 168 hours (one week) of contiguous history before you can build a
complete feature vector at all.

---

## Client examples

The same single-row call in four flavours. All are copy-pasteable as written.

### curl (bash / macOS / Linux / Git Bash)

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"season":3,"yr":1,"mnth":9,"hr":17,"holiday":0,"weekday":1,"workingday":1,"weathersit":1,"temp":0.62,"atemp":0.60,"hum":0.55,"windspeed":0.19,"lag_1":300.0,"lag_24":420.0,"lag_168":400.0,"roll_mean_24":210.5,"roll_std_24":150.2}'
```

### PowerShell (Invoke-RestMethod)

Build the body as a PowerShell hashtable and let `ConvertTo-Json` do the quoting — hand
-written JSON strings on the command line are where PowerShell quoting goes wrong.

```powershell
$body = @{
    season = 3; yr = 1; mnth = 9; hr = 17; holiday = 0
    weekday = 1; workingday = 1; weathersit = 1
    temp = 0.62; atemp = 0.60; hum = 0.55; windspeed = 0.19
    lag_1 = 300.0; lag_24 = 420.0; lag_168 = 400.0
    roll_mean_24 = 210.5; roll_std_24 = 150.2
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
    -ContentType 'application/json' -Body $body
```

Note: `curl` in PowerShell is an alias for `Invoke-WebRequest`, not the real curl, and it
does not take `-d`/`-H`. Use `Invoke-RestMethod` as above, or call `curl.exe` explicitly.

### Python (requests)

```python
import requests

payload = {
    "season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0,
    "weekday": 1, "workingday": 1, "weathersit": 1,
    "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.19,
    "lag_1": 300.0, "lag_24": 420.0, "lag_168": 400.0,
    "roll_mean_24": 210.5, "roll_std_24": 150.2,
}

r = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
r.raise_for_status()
print(r.json())                      # {'predicted_cnt': 484.91, ...}
print(r.headers["X-Process-Time-ms"])
```

`requests` is already in `requirements.txt`, so the project venv can run this as-is.

### Batch (Python)

```python
import requests

row = {
    "season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0,
    "weekday": 1, "workingday": 1, "weathersit": 1,
    "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.19,
    "lag_1": 300.0, "lag_24": 420.0, "lag_168": 400.0,
    "roll_mean_24": 210.5, "roll_std_24": 150.2,
}

r = requests.post(
    "http://127.0.0.1:8000/predict/batch",
    json={"items": [row, {**row, "hr": 3}]},
    timeout=30,
)
body = r.json()
print(body["count"], body["predictions"])   # 2 [484.91, 434.14]
```

---

## Errors

### 422 — validation failed

Any bad field returns FastAPI's standard `422 Unprocessable Entity` with a `detail`
array, one object per problem. Nothing reaches the model.

Out-of-range hour (`"hr": 99`), verbatim:

```json
{
  "detail": [
    {
      "type": "less_than_equal",
      "loc": ["body", "hr"],
      "msg": "Input should be less than or equal to 23",
      "input": 99,
      "ctx": {"le": 23}
    }
  ]
}
```

Missing field (`temp` omitted), verbatim — note `input` echoes the whole body you sent:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "temp"],
      "msg": "Field required",
      "input": { "season": 3, "yr": 1, "mnth": 9, "hr": 17, "...": "..." }
    }
  ]
}
```

For `/predict/batch`, `loc` includes the index of the offending item, e.g.
`["body", "items", 1, "hr"]`.

Common causes: a missing field (all 17 are required), a value outside its bound, a
string where a number belongs (`"temp": "hot"`), or an empty `items` array.

### 404 — no drift report yet

Only `/drift-report` returns 404, and only when `reports/drift_report.html` is absent.
The file is committed, so on a fresh clone you should get 200. If you deleted the
`reports/` directory, regenerate it:

```powershell
.\.venv\Scripts\python.exe -m scripts.simulate_drift
```

```bash
.venv/bin/python -m scripts.simulate_drift
```

`/drift` never 404s — it returns 200 with `"status": "no_report"` instead.

### Other codes

No endpoint returns 401, 403, or 429, because there is no auth and no rate limiting.
A 500 would mean an unhandled exception; check the server log line for that request.

---

## Response headers and timing

**`X-Process-Time-ms`** is added to **every** response by the `log_latency` HTTP
middleware in `src/app.py`. It measures the full server-side handling of the request —
routing, validation, the handler, and response serialisation — in milliseconds with two
decimals. Example: `x-process-time-ms: 60.18`.

The same middleware writes one log line per request:

```
2026-08-26 01:05:43,444 INFO driftguard request method=POST path=/predict status=200 latency_ms=60.18
```

**`latency_ms` in the body** of `/predict` and `/predict/batch` is a *different, narrower*
measurement: it is timed inside the handler, around the model call only. It excludes
JSON parsing, Pydantic validation, and response serialisation, so it is always smaller
than `X-Process-Time-ms`. Use the body value to reason about model cost and the header to
reason about what a client actually waits for.

Neither number includes network time, and the values in this document came from a
single machine.

Measured latency on the reference machine (Intel i5 11th-gen, 16 GB RAM, CPU-only,
single row), via `scripts/benchmark_latency.py`:

| Path | p50 | p95 | p99 |
|---|---|---|---|
| Raw XGBoost `predict` (model only) | 1.64 ms | 2.57 ms | 3.68 ms |
| End-to-end HTTP `POST /predict` | 12.3 ms | 28.7 ms | 38.1 ms |

Over 3,000 and 1,000 iterations respectively. These are **sequential single requests,
not a load test** — there are no concurrency or throughput numbers for this service.
In Docker on the same machine, `/predict` measured about 5 ms in-container.

---

## Not implemented

These are known gaps, stated plainly. This is a local demo service and none of them
were built.

- **No authentication.** No API key, no token, no user model. Anyone who can reach the
  port can call every endpoint.
- **No rate limiting.** No throttling, no quotas, no request-size cap beyond what
  uvicorn and Pydantic impose.
- **No API versioning.** Paths are unversioned (`/predict`, not `/v1/predict`). A schema
  change is a breaking change for every client.
- **No async batching or queueing.** The handlers are plain synchronous `def` functions;
  FastAPI runs them in a threadpool. `/predict/batch` is a single vectorised call in one
  request, not a background job or a request-coalescing queue.
- **No feature store.** The caller computes the lag and rolling features — see
  [You must supply the history features yourself](#you-must-supply-the-history-features-yourself).
- **No drift history.** `/drift` serves only the single latest summary; there is no trend
  over time.
- **No live accuracy monitoring.** No ground truth arrives after a prediction, so the
  service cannot tell you whether it was right.

Because the service binds to localhost and needs no credentials, the missing auth is a
deliberate scope decision rather than an oversight — but do not expose this port to a
network without putting something in front of it.
