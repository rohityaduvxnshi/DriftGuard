# Understanding DriftGuard

This is the long one. Read it once, start to finish, and you should be able to
explain any part of this project to someone else and change any part of it
without guessing.

It assumes you are a competent developer. It does **not** assume you have done
MLOps before. Terms are explained where they first appear, and the short
definitions also live in [GLOSSARY.md](GLOSSARY.md).

Everything here was read out of the code in this repository. Numbers are
measured, not estimated. Where something is not measured, it says so.

**Related docs:** [../README.md](../README.md) (what the project is) ·
[../HANDOVER.md](../HANDOVER.md) (read first if you just inherited this) ·
[DEPLOYMENT.md](DEPLOYMENT.md) (how to run it) · [API.md](API.md) (endpoint
reference) · [RUNBOOK.md](RUNBOOK.md) (operational tasks) ·
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) (how it was built, phase by
phase) · [GLOSSARY.md](GLOSSARY.md) · [AI_CONTEXT.md](AI_CONTEXT.md).

---

## Table of contents

1. [The mental model](#1-the-mental-model)
2. [The dataset](#2-the-dataset)
3. [Feature engineering (`src/data.py`)](#3-feature-engineering-srcdatapy)
4. [Leakage and honesty](#4-leakage-and-honesty)
5. [The baseline (`src/evaluate.py`)](#5-the-baseline-srcevaluatepy)
6. [The model (`src/train.py`)](#6-the-model-srctrainpy)
7. [Experiment tracking (MLflow)](#7-experiment-tracking-mlflow)
8. [Serving (`src/app.py` + `src/schemas.py`)](#8-serving-srcapppy--srcschemaspy)
9. [Drift monitoring (`src/drift.py`)](#9-drift-monitoring-srcdriftpy)
10. [Gated retraining (`src/retrain.py`)](#10-gated-retraining-srcretrainpy)
11. [Packaging (Docker)](#11-packaging-docker)
12. [CI](#12-ci)
13. [The test suite](#13-the-test-suite)
14. [File-by-file reference tour](#14-file-by-file-reference-tour)
15. ["How would I change X?"](#15-how-would-i-change-x)
16. [What this project deliberately does not do](#16-what-this-project-deliberately-does-not-do)

---

## 1. The mental model

### The problem

Given the hour of day, the calendar context, the weather, and how many bikes
were rented recently, predict how many bikes will be rented **this hour**.

That is a small supervised regression problem. It is not the interesting part.

### The one-sentence version of the whole system

DriftGuard takes a public hourly bike-rental dataset, engineers time-aware
features without leaking the future into the past, trains an XGBoost regressor
that must beat a "same hour last week" baseline before it is allowed to exist,
serves it over HTTP as a FastAPI service, watches incoming batches for
distribution drift with Evidently, and — when drift fires — trains a *candidate*
replacement model and **refuses to deploy it automatically**, leaving that
decision to a human.

The last clause is the point of the project. Everything else is scaffolding that
makes the last clause demonstrable.

### Why the gate matters

The naive version of "MLOps automation" is: detect drift → retrain → deploy.
That pipeline will, sooner or later, automatically ship a worse model, because
a drift alarm does not tell you *why* the distribution moved. It might be a real
change in the world, or it might be a broken upstream data feed. See
[§10](#10-gated-retraining-srcretrainpy) for the full argument.

### End-to-end data flow: `hour.csv` to an HTTP response

```
  data/raw/hour.csv                     (17,379 rows, 2011-01-01 .. 2012-12-31)
        |
        |  src/data.py : load_raw()
        |    parse dteday, dt = dteday + hr hours, sort chronologically
        v
  raw frame, one row per observed hour
        |
        |  src/data.py : build_features()
        |    1. reindex onto a COMPLETE hourly index (17,544 slots, 165 are gaps)
        |    2. lag_1 / lag_24 / lag_168      = cnt.shift(1|24|168)
        |    3. roll_mean_24 / roll_std_24    = cnt.shift(1).rolling(24, min_periods=24)
        |    4. keep only real (non-synthetic) rows, then dropna()
        v
  engineered frame: dt + 17 FEATURES + cnt        (15,550 rows)
        |
        |  src/data.py : chronological_split()  70 / 15 / 15, NO shuffle
        v
  train 10,885        val 2,332          test 2,333
  (to 2012-06-12)     (to 2012-09-17)    (to 2012-12-31)
        |                  |                   |
        |  fit             |  early stopping   |  final, untouched evaluation
        v                  v                   v
  src/train.py : train()  ->  XGBRegressor
        |                          |
        |                          +--> src/evaluate.py : must beat seasonal-naive
        |                          |      (test RMSE 50.94 vs 107.22) or the run fails
        |                          |
        |                          +--> MLflow: params, metrics, model artifact,
        |                          |    registry entry "driftguard-demand"
        |                          v
        |                   models/model.json     (1.5 MB, committed)
        |                          |
        v                          v
  src/app.py : lifespan() loads model.json ONCE at process start
        |
        v
  POST /predict  {17 fields}
        |  Pydantic v2 validates bounds        -> 422 on bad input
        |  _to_frame(): DataFrame[data.FEATURES]  (exact column order)
        |  model.predict(X)
        |  max(0.0, float(pred))               -> demand cannot be negative
        v
  200 {"predicted_cnt": 420.19, "model_name": "driftguard-demand",
       "latency_ms": 1.9}         + header X-Process-Time-ms
```

### The drift / retrain loop

```
  models/reference.csv  =  training features (17 cols) + the served model's
                           predictions on them (1 col)  =  18 columns
        |
        |                    incoming batch (same 17 feature columns)
        |                            |
        |                            |  src/drift.py : add_predictions()
        |                            v
        |                    batch + prediction column (18 cols)
        v                            v
  +-------------------- src/drift.py : compute_drift() --------------------+
  |  Evidently Report([DataDriftPreset()]).run(current, reference)         |
  |    numerical cols  -> Wasserstein distance (normed), threshold 0.10    |
  |    categorical cols-> Jensen-Shannon distance,        threshold 0.10   |
  |    drift_share = drifted columns / 18                                  |
  |    dataset_drift = drift_share >= 0.50   (DRIFT_SHARE_THRESHOLD)       |
  +------------------------------------------------------------------------+
        |                                        |
        |  writes                                |  returns summary dict
        v                                        v
  reports/drift_summary.json             src/retrain.py : check_and_maybe_retrain()
  reports/drift_report.html                        |
        |                                          +-- dataset_drift False?
        |  served read-only by                     |     -> {"triggered": False,
        |  GET /drift and GET /drift-report        |         "promoted": False}
        v                                          |        nothing is trained
   the API never runs Evidently                    |
                                                   +-- dataset_drift True?
                                                         1. measure production metrics
                                                         2. train candidate on train+val
                                                            (last 10% = early-stop only)
                                                         3. evaluate on the SAME test set
                                                         4. register a NEW MLflow version
                                                         5. promoted = False   <-- ALWAYS
                                                         6. return a recommendation string
                                                                |
                                                                v
                                                       a human reads it, and only then:
                                                       promote(version)
                                                         -> overwrites models/model.json
```

Two things to notice in that diagram:

- **Serving never touches Evidently.** `GET /drift` reads a JSON file that some
  offline process wrote. That is why the Docker image can omit Evidently and
  MLflow entirely.
- **`promoted` is a literal `False` in the source.** It is not a config flag you
  might forget to set. A test asserts the served model file is byte-identical
  before and after a drift-triggered retrain.

---

## 2. The dataset

**UCI Bike Sharing Dataset**, the hourly file (`hour.csv`). It is the rental
count of a bike-share system in Washington D.C., one row per hour, joined with
that hour's calendar and weather context.

- **Range:** 2011-01-01 00:00 to 2012-12-31 23:00.
- **Rows:** 17,379.
- **Hours in that range:** 17,544. So **165 hours (0.94%) are missing** from the
  raw file. This matters enormously — see [§3](#3-feature-engineering-srcdatapy).
- **Committed to git** (1.1 MB) at `data/raw/hour.csv`, so a fresh clone works
  with zero network access. `scripts/download_data.py` still exists as a
  fallback and no-ops when the file is present.

### The raw columns

| Column | Meaning |
|---|---|
| `instant` | Row index in the original file. Used here only to tell real rows from synthetic gap rows. |
| `dteday` | Date (`YYYY-MM-DD`). |
| `season` | 1 winter, 2 spring, 3 summer, 4 fall. |
| `yr` | 0 = 2011, 1 = 2012. |
| `mnth` | Month, 1–12. |
| `hr` | Hour of day, 0–23. |
| `holiday` | 1 if the day is a holiday. |
| `weekday` | Day of week, 0–6. |
| `workingday` | 1 if it is neither a weekend nor a holiday. |
| `weathersit` | 1 clear, 2 mist, 3 light rain/snow, 4 heavy rain/snow. |
| `temp` | Temperature, **already normalized by the dataset authors to [0, 1]**. |
| `atemp` | "Feels-like" temperature, normalized to [0, 1]. |
| `hum` | Humidity, normalized to [0, 1]. |
| `windspeed` | Wind speed, normalized to [0, 1]. |
| `casual` | Rentals by non-registered users this hour. |
| `registered` | Rentals by registered users this hour. |
| `cnt` | **Target.** Total rentals this hour. `cnt = casual + registered`, exactly. |

The weather columns being pre-normalized is a small trap: `temp: 0.62` is not
0.62 °C. Do not try to interpret those values as physical units, and do not
"fix" them by rescaling — the model was trained on the normalized values and the
API expects them.

`src/data.py:load_raw()` adds one column: `dt = dteday + hr hours`, a real
timestamp, and sorts by it. Every downstream time operation uses `dt`.

---

## 3. Feature engineering (`src/data.py`)

This is the most important file in the repository to understand properly,
because it is where a plausible-looking model quietly becomes a lie.

### `build_features(raw)` walked through

```python
full_idx = pd.date_range(raw["dt"].min(), raw["dt"].max(), freq="h")
s = raw.set_index("dt").reindex(full_idx)
s.index.name = "dt"
```

Build a **complete, gap-free hourly index** covering the whole range — all
17,544 hourly slots — and reindex the raw data onto it. The 165 missing hours
now exist as rows full of `NaN`. This is the single most important line in the
file, and §3.1 below explains why.

```python
cnt = s[TARGET]
for h in LAG_HOURS:                     # LAG_HOURS = [1, 24, 168]
    s[f"lag_{h}"] = cnt.shift(h)
```

Three lag features: the rental count 1 hour ago, 24 hours ago (same hour
yesterday), and 168 hours ago (same hour last week). Because the index is now
gap-free, `shift(24)` moves exactly 24 hours, not 24 rows.

```python
past = cnt.shift(1)
s["roll_mean_24"] = past.rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).mean()
s["roll_std_24"]  = past.rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).std()
```

Two rolling features: the mean and standard deviation of `cnt` over the previous
24 hours. Two details, both deliberate:

- **`shift(1)` first, then `rolling(24)`.** Without the shift, the window at
  time *t* would include `cnt[t]` — the value you are trying to predict. The
  model would learn "the answer is roughly 24 times the window mean minus the
  other 23 values", which is not forecasting, it is arithmetic on the label.
  With the shift, the window covers exactly `t-24h … t-1h`.
- **`min_periods=ROLL_WINDOW`** (i.e. `min_periods=24`, equal to the window
  size). By default pandas will happily compute a mean over however many
  non-null values it found. That would silently produce a "24-hour mean" from 9
  observations near a data gap. Requiring a full window makes such rows `NaN`
  instead, and they get dropped. `tests/test_data.py:test_rolling_is_past_only`
  hand-checks this against the raw series.

```python
s = s[s["instant"].notna()]
s = s.reset_index()
keep = ["dt"] + FEATURES + [TARGET]
return s[keep].dropna().reset_index(drop=True)
```

Drop the synthetic rows we invented during the reindex (they are exactly the
rows where `instant` is `NaN` — the original file had no such row), then drop
any remaining row that is missing a feature or the target.

### 3.1 Why "shift 24 rows" is not "shift 24 hours"

Concrete example. Suppose the raw file is missing 05:00 and 06:00 on some day.
The raw rows, in file order, look like this:

```
row i-1 : 2011-03-15 04:00   cnt = 20
row i   : 2011-03-15 07:00   cnt = 180      <-- 05:00 and 06:00 simply absent
```

Now compute `lag_1` naively, without reindexing, as `raw["cnt"].shift(1)`:

```
lag_1 at 07:00  ->  20      (the value from 04:00)
```

The model is told "one hour ago there were 20 rentals" when in fact three hours
have passed. That is not a small error — 04:00 is the daily minimum and 07:00 is
the start of the commuter peak, so the feature is maximally misleading exactly
where it matters. `shift(24)` on raw rows would reach back 26 hours here.
`shift(168)` accumulates every gap in the intervening week.

After the reindex, the index contains all three hours:

```
2011-03-15 04:00   cnt = 20
2011-03-15 05:00   cnt = NaN      (synthetic gap row)
2011-03-15 06:00   cnt = NaN      (synthetic gap row)
2011-03-15 07:00   cnt = 180
```

`shift(1)` at 07:00 now lands on 06:00 and yields `NaN`. The row cannot be fully
populated, so it is **dropped** rather than fed to the model with a wrong value.
That is the trade this file makes everywhere: *lose the row rather than lie in
it.*

### 3.2 Why 17,379 becomes 15,550

Verified by re-running the pipeline:

| Step | Rows |
|---|---|
| Hourly slots in the full range | 17,544 |
| Real observations in `hour.csv` | **17,379** (165 gaps) |
| Dropped: warm-up (first 168 hours, no `lag_168` yet) | 161 |
| Dropped: gap-adjacent (a lag or rolling slot lands in a gap) | 1,668 |
| **Engineered rows** | **15,550** |

The warm-up loss is small and obvious: `lag_168` needs a week of history, and
the first week contains 161 real rows.

The gap-adjacent loss (1,668 rows) is the interesting number. One missing hour
poisons more than one downstream row: it breaks `lag_1` one hour later,
`lag_24` a day later, `lag_168` a week later, and the rolling window for each of
the following 24 hours. 165 gaps therefore cost roughly ten rows each. Losing
10.5% of the data to preserve correctness is the right trade, but you should
know you are paying it.

### 3.3 The 17 features

`FEATURES` is `CALENDAR + WEATHER + LAG_FEATURES + ROLL_FEATURES`, in that
order. **The order is load-bearing** — see [§8](#8-serving-srcapppy--srcschemaspy).

**Calendar (8) — treated as categorical for drift purposes**

| Feature | What it gives the model |
|---|---|
| `season` | Coarse annual seasonality. |
| `yr` | Year-over-year growth (this system grew a lot from 2011 to 2012). |
| `mnth` | Finer annual seasonality than `season`. |
| `hr` | The dominant signal. Demand has a sharp double-peaked commuter shape. |
| `holiday` | Holidays break the weekday commuter pattern. |
| `weekday` | Weekend demand is shaped differently (midday leisure, not commuter peaks). |
| `workingday` | The compact version of `weekday`+`holiday`; the model gets both. |
| `weathersit` | Categorical weather severity, complements the continuous columns. |

**Weather (4) — numerical, dataset-normalized to [0, 1]**

`temp`, `atemp`, `hum`, `windspeed`. Riders respond to comfort, so `atemp` is
usually more informative than `temp`, and high humidity or wind suppresses
casual ridership.

**Lags (3) — numerical**

`lag_1`, `lag_24`, `lag_168` = `cnt` one hour / one day / one week ago. `lag_1`
carries short-term momentum (a busy 08:00 usually means a busy 09:00), `lag_24`
and `lag_168` carry the daily and weekly seasonal level. These three are also
what the baseline in [§5](#5-the-baseline-srcevaluatepy) is built from.

**Rolling (2) — numerical**

`roll_mean_24` is the recent demand *level* (is this a busy period at all?),
`roll_std_24` is the recent demand *volatility* (a flat night versus a spiky
commuter day). Both exclude the current hour.

---

## 4. Leakage and honesty

"Leakage" means a feature contains information that would not be available at
prediction time. A leaky model scores brilliantly offline and fails
embarrassingly in production. Two rules in this project prevent it.

### Rule 1: `casual` and `registered` are never features

`cnt = casual + registered`, exactly, in every row. Including either column
would hand the model most of the answer: with `registered` alone it can predict
`cnt` almost perfectly, because registered riders are the large majority of
rentals. You would see an R² near 1.0 and conclude you had built something
excellent. You would have built a very expensive way to compute
`registered + casual`.

Both columns are excluded from `FEATURES` and never re-enter. `cnt` itself is
also not a feature — only *shifted* versions of it (the lags and rolling stats),
which are genuinely observable before the hour begins.

`tests/test_data.py:test_no_leakage_columns` asserts all three exclusions. It is
a three-line test that guards the entire credibility of the numbers in
[§6](#6-the-model-srctrainpy).

### Rule 2: the split is chronological, never shuffled

`chronological_split(df, train_frac=0.70, val_frac=0.15)` slices the
time-ordered frame with `iloc`. Measured boundaries:

| Split | Rows | Range |
|---|---|---|
| train | 10,885 | 2011-01-08 04:00 → 2012-06-12 09:00 |
| val | 2,332 | 2012-06-12 10:00 → 2012-09-17 13:00 |
| test | 2,333 | 2012-09-17 14:00 → 2012-12-31 23:00 |

A random shuffle would put 08:00 on 2012-10-05 in the training set and 09:00 on
the same day in the test set. Since `lag_1` at 09:00 *is* the observed count at
08:00, and the model has memorised 08:00's neighbourhood, the test score becomes
a measure of interpolation, not forecasting. Every time-series model evaluated
with a shuffled split reports a number that is too good.

The chronological split also matches how the model would actually be used: train
on the past, predict the future. The test window here is genuinely later data
the model has never seen — which is also why
`scripts/simulate_drift.py` builds its drifted batch from that window.

`tests/test_data.py:test_split_strictly_time_ordered` asserts
`train.max < val.min`, `val.max < test.min`, and that each split is internally
sorted.

---

## 5. The baseline (`src/evaluate.py`)

### What "seasonal-naive" means

A seasonal-naive forecast predicts that this period will look exactly like the
same period one season ago. For hourly data with a daily cycle, that is "the
same hour yesterday". For the weekly cycle, "the same hour last week".

It is a stupid model. That is exactly why it is the right thing to compare
against. If a gradient-boosted ensemble with 17 features cannot beat "look up
what happened at this hour last week", the ensemble is not adding value — it is
adding a deployment surface, a dependency tree, and an on-call rotation for no
gain. Publishing an R² without a baseline comparison tells the reader nothing,
because most of that R² is usually just seasonality that a lookup table also
captures.

### Why `lag_24` and `lag_168` *are* the naive predictions

```python
def seasonal_naive_predictions(df: pd.DataFrame, lag: int = 24) -> np.ndarray:
    return df[f"lag_{lag}"].to_numpy()
```

The whole function. This is not a shortcut — it is a definition. `lag_24[t]` is
already "the observed count 24 hours before *t*", which is precisely the
prev-day naive forecast for *t*. Re-deriving it would risk deriving it slightly
differently (off by a row near a gap, say) and quietly comparing the model to a
baseline that is not the one you described. Reusing the engineered column means
model and baseline are computed on identical, aligned data by construction.

`baseline_report(df)` returns both baselines plus `best_rmse = min(...)` — the
*harder* one to beat.

### The measured result

Test set, 2,333 hours:

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Seasonal-naive, same hour previous **day** (`lag_24`) | 130.89 | — | — | — |
| Seasonal-naive, same hour previous **week** (`lag_168`) | 107.22 | — | — | — |
| **XGBoost** | **50.94** | **31.87** | 27.1% | **0.943** |

XGBoost cuts RMSE by about **52%** against the stronger baseline
(50.94 vs 107.22). Interesting detail: the previous-*week* baseline beats the
previous-*day* one (107.22 vs 130.89), which tells you the weekly cycle
(weekday-versus-weekend structure) carries more signal than raw day-to-day
persistence.

### The gate

`train()` returns `beats_baseline: metrics["rmse"] < baseline["best_rmse"]`. The
module's `__main__` block then does:

```python
if not result["beats_baseline"]:
    raise SystemExit("Model does not beat naive baseline — investigate before proceeding.")
```

So `python -m src.train` **exits non-zero** if the model loses to a lookup
table. A precise note for when you call the code yourself: the `SystemExit` is
raised by the `__main__` block, not inside `train()` — calling
`train()` from your own script gets you the `beats_baseline` boolean and it is
your job to check it. `tests/test_train.py` checks it in two places.

### The four metrics, briefly

- **RMSE** (root mean squared error) — the square root of the mean squared
  error, in units of the target (bikes/hour). Squaring means big misses
  dominate. This is the headline metric here, and it is also what XGBoost is
  optimising (`objective="reg:squarederror"`), so training and evaluation agree.
- **MAE** (mean absolute error) — average absolute miss, also in bikes/hour, and
  much easier to explain: "typically off by about 32 bikes". Less sensitive to
  outliers than RMSE.
- **MAPE** (mean absolute percentage error) — average of `|error| / actual`, as a
  percentage.
- **R²** — the fraction of the variance in `cnt` the model explains. 1.0 is
  perfect; 0.0 is no better than always predicting the mean.

### Why MAPE misleads here

27.1% MAPE next to R² 0.943 looks contradictory. It is not. MAPE divides by the
actual value, and this target goes down to `cnt = 1` at 03:00 on a rainy
Tuesday. Predicting 4 when the truth is 1 is an absolute error of 3 bikes —
operationally meaningless — but a **300%** percentage error. A few hundred such
night hours drag the average up, no matter how good the daytime predictions are.

`regression_metrics()` documents this: `cnt` is always ≥ 1 in this dataset, so
MAPE is at least division-safe. But treat RMSE, MAE and R² as the real numbers
and MAPE as reported-for-completeness. This caveat is repeated in
[../README.md](../README.md) and [§16](#16-what-this-project-deliberately-does-not-do)
because it is the single most likely number to be quoted out of context.

---

## 6. The model (`src/train.py`)

### XGBoost in two paragraphs

XGBoost builds an ensemble of decision trees **sequentially**, where each new
tree is fitted to the *residuals* — the errors — of everything built so far.
Tree 1 makes a crude prediction. Tree 2 is trained to predict tree 1's mistakes.
Tree 3 predicts what tree 1 and 2 together still get wrong. The final prediction
is the sum of all trees' outputs, each scaled by the learning rate. This is
"gradient boosting": each tree takes a step down the gradient of the loss.

Why it fits this problem: the relationships here are non-linear and full of
interactions (hour 8 matters enormously on a working day and barely at all on a
Sunday; temperature matters more in spring than in a downpour). Trees capture
interactions natively, with no feature crosses to hand-engineer. It needs no
feature scaling — the normalized `[0,1]` weather columns and the `0–800`-ish lag
columns can sit side by side. It is fast on CPU for tabular data of this size
(15,550 rows × 17 columns trains in seconds). And it is the standard tool for
this class of problem, which matters for a portfolio project: an interviewer
recognises the choice instantly.

### Every hyperparameter in `PARAMS`

```python
PARAMS = dict(
    n_estimators=800,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_lambda=1.0,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=50,
    n_jobs=-1,
    random_state=42,
)
```

| Parameter | What it does |
|---|---|
| `n_estimators=800` | Maximum number of boosting rounds (trees). An **upper bound**, not a target — early stopping decides the actual count. |
| `max_depth=6` | Maximum depth of each tree. Depth 6 allows up to six-way feature interactions. Higher fits harder and overfits faster. |
| `learning_rate=0.05` | How much of each tree's correction is applied. Small values need more trees but generalise better. The classic trade against `n_estimators`. |
| `subsample=0.8` | Each tree sees a random 80% of the rows. Injects variance between trees, which reduces overfitting. |
| `colsample_bytree=0.8` | Each tree sees a random 80% of the columns. Stops one dominant feature (here, almost certainly `hr`) from being the first split in every tree. |
| `min_child_weight=3` | A leaf must carry at least this much summed instance weight. Blocks leaves that fit one or two rows, i.e. memorising noise. |
| `reg_lambda=1.0` | L2 penalty on leaf output values. Shrinks extreme leaf predictions. (XGBoost's default; kept explicit so it is visible.) |
| `objective="reg:squarederror"` | Optimise squared error — consistent with reporting RMSE. |
| `eval_metric="rmse"` | The metric early stopping watches on the validation set. |
| `early_stopping_rounds=50` | Stop if validation RMSE has not improved for 50 consecutive rounds. |
| `n_jobs=-1` | Use all CPU cores. |
| `random_state=42` | Fixed seed, so `subsample`/`colsample` draws are reproducible. Rerunning training gives the same model. |

### How early stopping uses the validation split

```python
model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
```

Training runs on `X_tr`/`y_tr`. After each boosting round XGBoost scores the
current ensemble on `eval_set` — the **validation** split, which is later in time
than train and earlier than test. When that score stops improving for 50 rounds,
training halts and `model.best_iteration` records where the best score was.

This is why three splits exist rather than two. The validation set influences the
model (it chooses the tree count), so it is no longer an unbiased estimate of
performance. The **test** split is never looked at during training — it is only
used after the fact, in `regression_metrics(y_te, model.predict(X_te))`. Reusing
val as test would report a number that had already been optimised against.

### What `train()` returns

```python
def train(*, save: bool = True, register: bool = True,
          n_estimators: int | None = None) -> dict
```

```python
{
    "run_id": "<mlflow run id>",
    "best_iteration": <int>,                    # whatever early stopping picked
    "metrics":  {"rmse": ..., "mae": ..., "mape": ..., "r2": ...},   # test set
    "baseline": {"naive_prev_day": {...}, "naive_prev_week": {...},
                 "best_rmse": ...},
    "beats_baseline": True,
}
```

The three keyword arguments are the seams that make the function testable and
CI-friendly: `save=False` skips writing `models/model.json`, `register=False`
skips the MLflow registry, and `n_estimators=30` makes a full run take seconds.
CI uses exactly that combination — see [§12](#12-ci).

### Why `mlflow` is imported lazily inside `train()`

```python
def train(...):
    import mlflow
    import mlflow.xgboost
    from src.evaluate import baseline_report, regression_metrics
```

The serving path is `src/app.py` → `from src.train import MODEL_PATH,
REGISTERED_MODEL, load_model`. If `import mlflow` sat at module scope in
`train.py`, importing `load_model` would drag MLflow (and, through
`src.evaluate`, more of scikit-learn) into every serving process — and into the
Docker image, since the import would fail at startup without it.

Moving those imports inside the function means the serving image can install
`requirements-serve.txt`, which contains no MLflow and no Evidently at all. The
module docstring says so explicitly. This one four-line detail is what makes the
740 MB image in [§11](#11-packaging-docker) possible.

The same reasoning does not apply to `src/retrain.py`, which imports `mlflow` at
module scope — retraining is an offline operation and never runs in the
container.

---

## 7. Experiment tracking (MLflow)

MLflow answers "which model is this, what produced it, and was it better than
the last one?" Without it, `models/model.json` is an anonymous binary blob.

### What gets logged, per run

From `train()`:

- **Params** — every key of `PARAMS` via `mlflow.log_params(params)`, plus two
  computed ones: `best_iteration` (where early stopping landed) and
  `n_features` (17).
- **Test metrics** — `test_rmse`, `test_mae`, `test_mape`, `test_r2`.
- **Baseline metrics** — `naive_prev_day_rmse`, `naive_prev_week_rmse`,
  `baseline_best_rmse`. Logging the baseline *alongside* the model in the same
  run is the habit worth copying: any future reader of that run can see the
  comparison without re-deriving it.
- **The model artifact** — `mlflow.xgboost.log_model(model, name="model",
  input_example=X_te.iloc[:2], registered_model_name="driftguard-demand")`. The
  `input_example` gets MLflow to infer and store a signature, so the artifact
  records what shape of input it expects.

`train_candidate()` in `src/retrain.py` logs a slightly different set: the tag
`stage=candidate`, params `train_window="train+val"` and `n_fit_rows`, the same
four test metrics, and the model.

### Backend and storage

```python
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "driftguard"
REGISTERED_MODEL = "driftguard-demand"
```

- **Tracking backend:** a local SQLite file, `mlflow.db` at the repo root.
- **Artifacts:** the local `mlruns/` directory.
- Both are **gitignored**. A fresh clone has neither; they are created on the
  first `python -m src.train`. Nothing breaks in the meantime — the tests are
  hermetic ([§13](#13-the-test-suite)) and the API does not use MLflow at all.

No tracking server, no database credentials, no cloud storage. That is a
deliberate scope decision, not an oversight: a remote tracking server is
infrastructure this project does not need, and it would have required an
account. Nothing here requires credentials of any kind.

### The registry

The **model registry** is MLflow's named-version index. Passing
`registered_model_name="driftguard-demand"` on `log_model` creates version 1,
then 2, then 3, … Versions are what `promote(version)` takes as its argument, and
what `check_and_maybe_retrain()` reports back in its recommendation string.

Note the asymmetry, because it is the whole design: **registering a version does
not deploy it.** The registry accumulates candidates; `models/model.json` is what
actually serves; `promote()` is the only bridge between them.

### How to browse it

```powershell
# Windows PowerShell, from the repo root
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```bash
# macOS / Linux
.venv/bin/python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open <http://127.0.0.1:5000>. You will see the `driftguard` experiment,
each run with its params and metrics, and the `driftguard-demand` registered
model with its versions. If you have never run training, the UI opens with an
empty experiment list — that is expected, not a bug.

MLflow is in `requirements.txt` but **not** in the Docker image.

---

## 8. Serving (`src/app.py` + `src/schemas.py`)

A FastAPI app, roughly 130 lines. Full endpoint reference is in
[API.md](API.md); this section explains the mechanics behind it.

### The lifespan handler: load the model once

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model(MODEL_PATH)
    logger.info("model loaded from %s (%d features)", MODEL_PATH, len(data.FEATURES))
    yield

app = FastAPI(title="DriftGuard", version="1.0", lifespan=lifespan)
```

Everything before `yield` runs once at startup; anything after would run at
shutdown (nothing needs to). The loaded model lives on `app.state.model` and each
handler reaches it through `request.app.state.model`.

Why this matters: `load_model()` reads and parses a 1.5 MB JSON model file. Doing
that per request would dominate the latency budget entirely. Doing it at import
time (a module-level global) would work but would make the module unimportable
without a model file present, breaking test collection. The lifespan handler is
the FastAPI-native answer, and it is also why the tests use
`with TestClient(app) as c:` — the context manager form is what triggers the
lifespan events.

### The latency middleware

```python
@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("request method=%s path=%s status=%d latency_ms=%.2f", ...)
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
    return response
```

Wraps **every** request, including `/health`, `/docs` and 422 responses. It does
two things: emits a structured log line
(`request method=POST path=/predict status=200 latency_ms=3.21`) and attaches the
`X-Process-Time-ms` response header so a client can see server-side time without
trusting its own clock.

Note the two different latency numbers. The header measures the whole
request/response cycle including validation and serialization; the `latency_ms`
field in the body is measured *inside* the handler and covers only the
prediction. When you are debugging "why is this slow", the gap between the two is
the framework overhead. The measured gap is real: model-only p50 is 1.64 ms
while HTTP p50 is 12.3 ms ([§14](#14-file-by-file-reference-tour), latency table).

### `_to_frame` and why column order matters

```python
def _to_frame(items: list[PredictionRequest]) -> pd.DataFrame:
    """Rows in exact FEATURES order (schema field names == feature names)."""
    return pd.DataFrame([i.model_dump() for i in items])[data.FEATURES]
```

The trailing `[data.FEATURES]` is the important part. XGBoost's booster is
trained on **positional** feature indices; column *names* are metadata that a
`DataFrame` may or may not carry into the prediction call. If a request arrived
with the JSON keys in a different order — and JSON objects have no guaranteed
order — `pd.DataFrame([...])` would produce columns in that order, and the model
would silently read `windspeed` where it expected `hum`. No exception, no
warning, just wrong numbers.

Selecting by `data.FEATURES` re-orders every batch into the exact training order.
It also means the schema field names must stay identical to the feature names —
if you add a feature, you add it in both places, and `_to_frame` needs no change
at all ([§15](#15-how-would-i-change-x)).

### The clamp

```python
def _predict(model, items):
    preds = model.predict(_to_frame(items))
    return [max(0.0, float(p)) for p in preds]
```

A squared-error regressor is unconstrained and can output small negative numbers
for very low-demand hours. "-3 bikes will be rented" is not a defensible API
response, so it is clamped at zero. This is a serving-layer decision, not a
modelling one: training metrics are computed on the raw model output, so the
clamp does not flatter the reported numbers. `src/drift.py:add_predictions()`
applies the identical clamp, so drift reference predictions and serving
predictions come from the same distribution.

### Pydantic v2 bounds and 422s

`src/schemas.py` declares every field with explicit bounds:

```python
season:     int   = Field(..., ge=1, le=4, description="1 winter .. 4 fall")
hr:         int   = Field(..., ge=0, le=23)
weathersit: int   = Field(..., ge=1, le=4)
temp:       float = Field(..., ge=0)
lag_1:      float = Field(..., ge=0)
```

Full bounds: `season` 1–4, `yr` ≥ 0, `mnth` 1–12, `hr` 0–23, `holiday` 0–1,
`weekday` 0–6, `workingday` 0–1, `weathersit` 1–4, the four weather columns ≥ 0,
all five history features ≥ 0. `...` marks each field **required**, so a missing
key is also rejected.

FastAPI turns any Pydantic validation failure into a **422 Unprocessable Entity**
with a body naming the offending field. This is free, and it is worth
understanding what it buys: the model would happily accept `hr: 99` and return a
confident number extrapolated from nothing. Rejecting garbage at the edge is
cheaper than explaining a nonsense prediction later.
`tests/test_api.py:test_predict_invalid_returns_422` covers three failure
shapes: out-of-range value, missing field, wrong type.

`model_config["json_schema_extra"]["example"]` supplies the worked example that
appears pre-filled in the Swagger UI at `/docs` — so a new user can hit "Try it
out" and get a real prediction without composing a payload by hand.

Response models are `PredictionResponse` (`predicted_cnt`, `model_name`,
`latency_ms`), `BatchPredictionResponse` (`predictions`, `count`, `latency_ms`)
and `HealthResponse` (`status`, `model_loaded`, `model_name`, `n_features`).

### Why `/drift` only reads a JSON file

```python
@app.get("/drift")
def drift_summary():
    if DRIFT_SUMMARY.exists():
        summary = json.loads(DRIFT_SUMMARY.read_text())
        summary["report_url"] = "/drift-report"
        return summary
    return {"status": "no_report", "message": "No drift computed yet. ...",
            "report_url": "/drift-report"}
```

`src/app.py` never imports `src/drift.py`. `/drift` reads
`reports/drift_summary.json`, adds a link, and returns it. Three consequences:

1. **The image stays small.** Evidently, and its transitive dependency tree, are
   absent from `requirements-serve.txt`.
2. **The endpoint is fast and cannot fail loudly.** Running a full Evidently
   report over thousands of rows takes seconds and allocates heavily. As a
   synchronous request handler it would block a worker; here it is a file read.
   `/drift` always returns 200 — with the summary if one exists, with a
   `"no_report"` stub if not.
3. **Drift computation is explicitly an offline job.**
   `python -m scripts.simulate_drift` or `python -m src.retrain` writes the JSON;
   the API publishes it. That is the correct shape for real monitoring too — you
   compute drift on a schedule over a window, not per request.

`/drift-report` serves `reports/drift_report.html` (4.5 MB, committed) via
`FileResponse`, and returns **404** with a JSON body if no report has been
generated.

---

## 9. Drift monitoring (`src/drift.py`)

### What drift is

A model learns the relationship between inputs and outputs *as they were in the
training data*. When the world moves, that relationship decays — silently. There
is no exception, no error rate spike, no failing health check. The model keeps
returning confident numbers that are increasingly wrong. Drift monitoring is how
you find out before your users do.

Three kinds, and the distinction matters:

- **Data drift** — the *input* distribution changes. A new office block opens
  near a station; a heatwave shifts the temperature distribution. Detectable
  immediately, from inputs alone.
- **Prediction drift** — the *output* distribution changes. The model starts
  predicting systematically higher or lower than it used to. Also detectable
  immediately, and a useful sanity check: input drift that does *not* move
  predictions may be in features the model ignores.
- **Concept drift** — the *relationship* between inputs and outputs changes. The
  same weather and the same recent counts now imply different demand (a
  competing service launched, say). This is the dangerous one, and **it cannot be
  detected from inputs alone** — you need ground truth. This project does not
  detect it, and [§16](#16-what-this-project-deliberately-does-not-do) says so.

DriftGuard detects the first two.

### Why the reference has 18 columns

```python
def build_reference(save: bool = True, model=None) -> pd.DataFrame:
    tr, _, _ = data.chronological_split(data.load_dataset())
    ref = add_predictions(tr[data.FEATURES], model=model)
```

`models/reference.csv` is the **training** feature distribution (10,885 rows, 17
columns) plus a `prediction` column holding the served model's output on those
same rows. 17 + 1 = **18 columns**.

Training is the right reference because it is, by definition, the world the model
believes in. And bundling predictions into the same frame means a *single*
Evidently report covers both data drift (the 17 features) and prediction drift
(the `prediction` column), with no second pipeline. `compute_drift()` adds the
prediction column to the incoming batch too, if it is not already there:

```python
cur = current if PRED_COL in current.columns else add_predictions(current, model)
cols = data.FEATURES + [PRED_COL]
```

`DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)`
tells Evidently which is which: the 8 calendar columns are categorical (small
integer codes), the 4 weather + 3 lag + 2 rolling + 1 prediction columns are
numerical.

### The two distance measures, intuitively

Evidently auto-selects a statistical test per column, based on column type and
batch size. At this project's batch sizes (n ≈ 2,000–2,333) it picks:

**Wasserstein distance (normed)** — for numerical columns. Also called "earth
mover's distance". Picture both distributions as piles of sand on a number line.
The Wasserstein distance is the minimum amount of work — sand moved, times how
far — needed to reshape one pile into the other. "Normed" divides by the spread
of the reference, so the result is scale-free: a value of 0.9 means the
distribution moved by about 0.9 reference standard deviations. It is intuitive
and sensitive to *how far* things moved, not just *that* they moved.

**Jensen-Shannon distance** — for categorical columns. It measures how
distinguishable two probability distributions are: 0 when identical, 1 when they
share no support at all. Concretely, if `season` was 25% winter in training and
is 60% winter in the current batch, JS distance rises. It is symmetric and
bounded, which makes a fixed threshold meaningful.

Both use a **per-column threshold of 0.1**: a column is flagged as drifted when
its distance ≥ 0.1. (Evidently would switch to Kolmogorov–Smirnov / chi-square
for batches under roughly 1,000 rows. This project never hits that path, but if
you shrink batch sizes, expect `methods_used` in the summary to change — the code
records the method per column precisely so this stays visible rather than
surprising.)

### The dataset-level threshold

```python
DRIFT_SHARE_THRESHOLD = 0.5  # flag dataset drift when >= this share of columns drift
...
"dataset_drift": bool(share is not None and share >= threshold),
```

`drift_share` = drifted columns ÷ 18. `dataset_drift` fires when at least **half**
the columns drifted. One column moving is noise or a seasonal quirk; nine of
eighteen moving is a different world. `compute_drift()` takes `threshold` as a
keyword argument, so the constant is a default and not a hard-coded rule.

### Measured calibration

| Batch | drift share | drifted columns | `dataset_drift` |
|---|---|---|---|
| In-distribution control (2,000 rows sampled from the reference) | **0.000** | 0 / 18 | **False** |
| Simulated-drift batch (2,333 rows, the test window, shifted) | **0.722** | **13 / 18** | **True** |

That is a clean separation with a lot of daylight around the 0.5 threshold: no
false alarm on the control, a decisive flag on the shifted batch. Both cases are
asserted in `tests/test_drift.py`, so a change that breaks the calibration fails
CI.

The 13 flagged columns, from the committed `reports/drift_summary.json`: `temp`,
`atemp`, `hum`, `windspeed`, `lag_1`, `lag_24`, `lag_168`, `roll_mean_24`,
`roll_std_24`, `prediction`, `season`, `yr`, `mnth`. Note `prediction` in that
list — prediction drift is detected, with a Wasserstein score of 0.961 against a
threshold of 0.1. Note also that `season`, `yr` and `mnth` drift for a completely
different reason: the batch is drawn from the test window, which is genuinely
later in time (autumn/winter 2012) than the training window. That is real
temporal drift, not engineered.

### The summary structure

`compute_drift()` returns and writes a JSON-able dict:

```python
{
  "n_current": 2333, "n_reference": 10885, "n_columns": 18,
  "drift_share": 0.7222…, "n_drifted_columns": 13, "threshold": 0.5,
  "dataset_drift": true,
  "prediction_drift": {"drifted": true, "method": "Wasserstein distance (normed)",
                       "score": 0.9612…, "threshold": 0.1},
  "drifted_columns": [...],
  "methods_used": ["Jensen-Shannon distance", "Wasserstein distance (normed)"],
  "report_path": "reports/drift_report.html",
  "per_column": { "<col>": {"method": ..., "score": ..., "threshold": ...,
                            "drifted": ...}, ... }
}
```

It is extracted by walking `snapshot.dict()["metrics"]` and matching on
`metric_name`: entries starting with `DriftedColumnsCount` give the share and
count, entries starting with `ValueDrift` give one per-column record each. Every
per-column entry carries the method and threshold Evidently actually used, so the
report is self-documenting — you never have to guess which test produced a score.

`save_report` writes the HTML via `snapshot.save_html()`; `save_summary` writes
the JSON. Both default to `True` and both are turned off in most tests.

### How the drift is engineered — and that it is engineered

**This dataset is 2011–2012 and has no live stream.** There is no natural drift
to observe, so it is manufactured, in the open, in
`scripts/simulate_drift.py:make_drifted_batch()`:

```python
_, _, te = data.chronological_split(data.load_dataset())
cur = te[data.FEATURES].copy().reset_index(drop=True)
cur["temp"]      = np.clip(cur["temp"] + 0.25, 0, 1)
cur["atemp"]     = np.clip(cur["atemp"] + 0.25, 0, 1)
cur["hum"]       = np.clip(cur["hum"] - 0.25, 0, 1)
cur["windspeed"] = np.clip(cur["windspeed"] + 0.20, 0, 1)
for c in ["lag_1", "lag_24", "lag_168", "roll_mean_24", "roll_std_24"]:
    cur[c] = cur[c] * 1.6
```

It starts from the **real held-out test window** — genuinely later data the model
never saw — and applies a documented shift: a warmer, drier, windier weather
regime (+0.25 temp and atemp, −0.25 humidity, +0.20 windspeed, all clipped to the
dataset's [0,1] range) and a ~60% ridership surge (×1.6 on the five count-derived
history features).

The control case, `make_indistribution_batch(n=2000, seed=1)`, samples 2,000 rows
straight from the reference with no modification.

Be straightforward about this when you present the project. The honest framing is:
*the detection mechanism is real and calibrated; the drift it detects is a
deliberate, documented simulation, because the dataset is historical.* Claiming
it caught a real-world shift would be false, and anyone who reads
`simulate_drift.py` will see the multiplication by 1.6 in ten seconds.

---

## 10. Gated retraining (`src/retrain.py`)

The centrepiece.

### `check_and_maybe_retrain()` control flow

```python
def check_and_maybe_retrain(current_batch: pd.DataFrame, *,
                            threshold: float = drift.DRIFT_SHARE_THRESHOLD,
                            save_report: bool = True,
                            save_summary: bool = True) -> dict
```

**Step 1 — load the served model.** `model = load_model()` reads
`models/model.json`. The same object is reused for the drift computation and for
the production-metrics measurement, so both refer to the model that is actually
serving traffic right now, not a re-trained approximation of it.

**Step 2 — compute drift.** `drift.compute_drift(current_batch, threshold=...,
model=model, ...)` returns the summary from
[§9](#9-drift-monitoring-srcdriftpy).

**Step 3 — the gate.**

```python
if not summary["dataset_drift"]:
    return {"triggered": False, "drift_share": summary["drift_share"], "promoted": False}
```

No drift, no work. Nothing is trained, nothing is written, nothing is registered.
Training is expensive and pointless when the input distribution has not moved.

**Step 4 — measure production.** `prod = production_metrics(model=model)`
evaluates the currently-served model on the held-out test set. This is the
number the candidate has to beat, and measuring it now (rather than trusting a
number recorded months ago in MLflow) means the comparison is against the model
that is really deployed, on the same data, in the same process.

**Step 5 — train the candidate.** `candidate = train_candidate(register=True)`.

**Step 6 — return a recommendation, not an action.**

```python
improved = candidate["metrics"]["rmse"] < prod["rmse"]
return {
    "triggered": True,
    "drift_share": ...,
    "production": {"metrics": prod},
    "candidate": candidate,
    "candidate_improves_rmse": improved,
    "promoted": False,  # ALWAYS false — promotion is a separate manual step
    "recommendation": (
        f"Candidate v{candidate['version']} test RMSE {…:.2f} vs production {…:.2f}. "
        + ("Review the drift report and promote if the gain holds across slices."
           if improved else
           "Candidate does NOT improve RMSE — do not promote; investigate the drift.")
    ),
}
```

### Why the candidate trains on train+val with a 10% tail for early stopping

```python
tr, va, te = _splits()
fit = pd.concat([tr, va]).reset_index(drop=True)   # time-ordered, most recent data
k = int(len(fit) * 0.90)
X_fit, y_fit = data.to_xy(fit.iloc[:k])
X_es,  y_es  = data.to_xy(fit.iloc[k:])
X_te,  y_te  = data.to_xy(te)
```

Retraining exists because the world moved, so the candidate should see as much
recent data as it legitimately can. `train+val` is both **larger** (13,217 rows
instead of 10,885) and **fresher** (it now includes everything up to
2012-09-17 rather than stopping at 2012-06-12).

But early stopping still needs a held-out set to watch. Taking the last 10% of
the combined window keeps that set chronologically after the fit data — the same
past-to-future arrangement the original training used — without touching the
test split.

**Why the test set stays untouched:** it is the only unbiased yardstick left. If
the candidate were early-stopped on the test set, its test RMSE would be
optimistically biased, and comparing it to the production model's *honest* test
RMSE would be comparing two different things. The candidate would appear to win
by construction. Keeping test pristine is what makes the line "candidate 46.81 vs
production 50.94" mean anything at all.

### Why `promoted` is hard-coded `False`

It is a literal, on one line, with a comment. It is not read from an environment
variable, not derived from `candidate_improves_rmse`, not behind a config flag.
There is no code path through `check_and_maybe_retrain()` that touches
`models/model.json`.

Measured demo result: the candidate scored test RMSE **46.81** against
production's **50.94** — a genuine improvement — and it was **still not
promoted**. That is the demonstration. The function refuses to promote even when
the numbers say it should.

### Why auto-promotion is a bad idea

Three reasons, in order of how often they bite:

1. **Aggregate metrics hide slice regressions.** RMSE 46.81 beats 50.94 across
   2,333 hours. It says nothing about whether the candidate got *worse* on
   weekday commuter peaks — the hours that actually matter operationally — while
   getting better on quiet nights, where most rows live. A model can improve on
   average and regress exactly where it counts. The recommendation string names
   this explicitly: *"promote if the gain holds across slices."*
2. **"Drift" is often a data-quality bug, not a real shift.** A sensor fails and
   reports 0.0 humidity. An upstream join breaks and `lag_24` comes through
   scaled wrong. A timezone change shifts every `hr` by one. All of these look
   exactly like drift to a statistical test. Retraining on that batch teaches the
   model the bug. Auto-deploying then bakes the bug into production, and — worst
   of all — the drift alarm goes quiet, because the model now matches the broken
   data. You have automated away your own smoke detector.
3. **Automated deployment removes the human who would have asked "why?"** Drift
   is a *signal to investigate*, not an instruction to execute. The five minutes
   someone spends opening `reports/drift_report.html` and asking "why did
   humidity move 1.2 standard deviations overnight?" is the entire value of the
   monitoring.

The lazy, correct design is: automate the expensive, boring part (detect, train,
evaluate, register, write up the comparison) and stop at the one decision a human
should make in thirty seconds with the evidence in front of them.

### `promote()`

```python
def promote(version: str | int) -> str:
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.xgboost.load_model(f"models:/{REGISTERED_MODEL}/{version}")
    model.save_model(str(MODEL_PATH))
    return f"Promoted {REGISTERED_MODEL} v{version} -> {MODEL_PATH}"
```

Four lines. Loads a specific registry version and overwrites
`models/model.json`. The running service does **not** pick this up
automatically — the model is loaded once in the lifespan handler, so a restart is
required. Step-by-step promotion instructions are in [RUNBOOK.md](RUNBOOK.md).

The `__main__` block of `src/retrain.py` runs the whole demo and prints the exact
promote command with the new version number filled in.

### The test that enforces it

```python
def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
...
    before = _hash(retrain.MODEL_PATH)
    r = retrain.check_and_maybe_retrain(make_drifted_batch(), ...)
    assert r["triggered"] is True
    assert r["candidate"]["version"] is not None
    assert r["promoted"] is False
    # CRITICAL: the served model must be byte-identical until an explicit promote.
    assert _hash(retrain.MODEL_PATH) == before
```

A sha256 comparison of `models/model.json` before and after a drift-triggered
retrain. Not "the file was not overwritten with something equivalent" — literally
byte-identical. If anyone ever adds a well-meaning `if improved: promote(...)`,
this test fails immediately and CI blocks the merge. The gate is enforced by a
test, not by a convention or a comment.

---

## 11. Packaging (Docker)

### The lean dependency set

`requirements-serve.txt` is what the image installs:

```
numpy==2.5.0
pandas==2.3.3
scikit-learn==1.9.0
xgboost-cpu==3.3.0
fastapi==0.139.0
uvicorn[standard]==0.49.0
pydantic==2.13.4
```

Absent versus `requirements.txt`: **mlflow**, **evidently**, **requests**,
**ruff**, **pytest**, **httpx**. None of them is reachable from the serving path,
which is exactly why `train.py` imports MLflow lazily
([§6](#6-the-model-srctrainpy)) and `/drift` reads a JSON file
([§8](#8-serving-srcapppy--srcschemaspy)). scikit-learn stays because
`XGBRegressor` is a scikit-learn-API wrapper and needs it (and scipy).

### `xgboost-cpu` instead of `xgboost` — 740 MB instead of 1.73 GB

The regular `xgboost` manylinux wheel declares dependencies on NVIDIA CUDA
runtime libraries (`nvidia-*`, `nccl`) — roughly 400 MB of GPU support that a
CPU-only container can never use. The first build of this image was **1.73 GB**.

`xgboost-cpu==3.3.0` is the official CPU-only build of the same package, same
version. The import statement is unchanged (`import xgboost`), and predictions
are identical. Image size after the swap: **740 MB**.

The split exists only in `requirements-serve.txt` — `requirements.txt` keeps the
regular wheel for training and development.

### The Dockerfile, section by section

```dockerfile
FROM python:3.12-slim
```
Slim Debian base with Python 3.12, matching the development version exactly.

```dockerfile
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
```
Unbuffered stdout so logs appear immediately under `docker logs`; no `.pyc`
files and no pip cache, both of which would only inflate layers.

```dockerfile
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
```
Dependencies **before** application code, so the expensive install layer is
cached and a source edit rebuilds in seconds rather than minutes.

```dockerfile
COPY src/ ./src/
COPY models/model.json ./models/model.json
COPY reports/drift_report.html reports/drift_summary.json ./reports/
```
What is baked in: the application, the trained model, and the two drift
artifacts. That is why `/predict`, `/drift` and `/drift-report` all work with no
external artifact store, no volume mount, and no network access.

What is **not** baked in, per `.dockerignore`: `tests/`, `data/`, `docs/`,
`mlruns/`, `mlflow.db`, `.git/`, `.github/`, `requirements.txt`, and
`models/reference.csv` (used only for offline drift *computation*, never for
serving).

```dockerfile
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
```
The process runs as a non-root user. Standard container hygiene: a compromised
process should not be root inside its own filesystem.

```dockerfile
HEALTHCHECK --interval=30s --timeout=3s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2).status==200 else 1)"
```
A stdlib health check. `curl` is not installed in `python:3.12-slim`, and
installing it purely for a health check would add a package and a layer for
something `urllib.request` already does. The 25 s start period covers model load.

```dockerfile
CMD ["sh", "-c", "uvicorn src.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
```
`--host 0.0.0.0` because binding to localhost inside a container makes the port
unreachable from outside it. `${PORT:-8000}` means the port is overridable by
environment variable but **defaults to 8000**, matching the local uvicorn command
so there is exactly one port number to remember across the whole project.

`docker-compose.yml` builds the image, tags it `driftguard:local`, maps host
8000 → container 8000, sets `PORT=8000`, and restarts unless stopped. No
database, no second service.

```powershell
docker compose up --build      # http://localhost:8000
```

In-container `/predict` was measured at roughly 5 ms on the same machine.

Cloud deployment (a hosting provider, a reverse proxy, DNS, a keep-alive cron)
was **removed during the handover**. This project runs on localhost only, and
nothing in it needs an account, an API key, or an environment variable to work.

---

## 12. CI

`.github/workflows/ci.yml` is the only workflow. It triggers on pushes to `main`
and on every pull request, runs sequentially, and any failing step blocks.

| # | Step | What it protects against |
|---|---|---|
| 1 | `actions/checkout@v4` | — |
| 2 | `actions/setup-python@v5` (3.12, pip cache) | Version skew: CI runs the same Python as development. |
| 3 | `pip install -r requirements.txt` | A pin that no longer resolves, or a dependency that vanished from the index. |
| 4 | `ruff check .` | Lint errors, unused imports, dead code — cheap and fast, so it runs before anything slow. |
| 5 | `python scripts/download_data.py` | Now a no-op (`hour.csv` is committed) but kept so the fallback path stays exercised and does not silently rot. |
| 6 | `pytest -q` | All 19 tests: leakage, chronological ordering, hand-checked lags, baseline gate, API contract, drift calibration, and the promotion gate. |
| 7 | Training smoke test — `train(save=False, register=False, n_estimators=30)` | That training actually *runs* end to end on real data. Cheap (30 trees), and it catches breakage the unit tests miss, such as an incompatible XGBoost API change. `save=False` means it cannot overwrite the committed model. |
| 8 | `docker build -t driftguard:ci .` | A broken Dockerfile, a missing `COPY` source, or a `requirements-serve.txt` package that does not exist. Building the image is the only way to know the image builds. |

The pipeline has been genuinely red once — a test that depended on a local,
gitignored `mlflow.db` and therefore failed on a fresh clone — and green after
the fix. So "CI blocks on failure" is verified behaviour, not an assumption. That
incident is also why the tests are hermetic ([§13](#13-the-test-suite)).

**CI needs no secrets.** No API keys, no registry credentials, no deploy tokens.
Fork it and it runs.

---

## 13. The test suite

19 tests. Full run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```bash
.venv/bin/python -m pytest -q
```

| File | Test | Property it guarantees |
|---|---|---|
| `test_data.py` | `test_no_nan_in_model_matrix` | No NaN survives into `X` or `y`. XGBoost tolerates NaN, so a broken feature would train "successfully" and be wrong. |
| `test_data.py` | `test_no_leakage_columns` | `casual`, `registered` and `cnt` are not in `FEATURES`. The credibility of every metric depends on this. |
| `test_data.py` | `test_split_strictly_time_ordered` | `train.max < val.min < test.min`, and each split is internally sorted. No accidental shuffle. |
| `test_data.py` | `test_lag_features_match_raw_by_hand` | `lag_1`/`lag_24`/`lag_168` on a mid-frame row equal the raw `cnt` at exactly `t − h` hours. The gap-free reindex actually works. |
| `test_data.py` | `test_rolling_is_past_only` | `roll_mean_24` equals the mean of raw `cnt` over `t−24h … t−1h` — and the window is exactly 24 long. The current hour is excluded. |
| `test_train.py` | `test_evaluate_helpers` | Perfect predictions give RMSE 0 / MAPE 0 / R² 1, and `seasonal_naive_predictions(df, 24)` is exactly the `lag_24` column. The metrics themselves are correct. |
| `test_train.py` | `test_saved_model_loads_and_predicts_reasonably` | The **committed** `models/model.json` loads, returns finite predictions of the right shape, and still beats the baseline. Serving parity: the artifact in the repo is the model the numbers describe. |
| `test_train.py` | `test_smoke_train_produces_model_beating_naive` | A hermetic 40-tree run produces all four finite metrics and `beats_baseline is True`. Training works end to end from raw data. |
| `test_api.py` | `test_health` | `/health` returns 200, `status: "ok"`, `model_loaded: true`, `n_features: 17`. The lifespan handler ran. |
| `test_api.py` | `test_predict_valid_returns_number` | A valid payload returns 200 with a non-negative `predicted_cnt` and a non-negative `latency_ms`. |
| `test_api.py` | `test_predict_invalid_returns_422` | Three failure shapes — out-of-range (`hr: 99`), missing field, wrong type (`temp: "hot"`) — all return 422. Garbage is rejected at the edge. |
| `test_api.py` | `test_predict_batch` | `/predict/batch` returns `count == 2`, two predictions, all non-negative. |
| `test_api.py` | `test_drift_endpoints` | `/drift` always returns 200 with `report_url == "/drift-report"`; `/drift-report` returns 200 or 404 (both valid). The API never 500s because a report is missing. |
| `test_drift.py` | `test_in_distribution_no_flag` | The control batch yields `dataset_drift is False` and share below threshold. **No false alarms.** |
| `test_drift.py` | `test_simulated_drift_flag` | The drifted batch yields `dataset_drift is True`, share ≥ threshold, **and** `prediction_drift.drifted is True`. Both data and prediction drift are caught. |
| `test_drift.py` | `test_report_and_summary_written` | The HTML report (> 1000 chars, contains "html") and the JSON summary are actually written to disk. |
| `test_retrain.py` | `test_no_drift_no_trigger` | No drift → `triggered False`, `promoted False`, and `model.json` sha256 unchanged. Nothing is trained. |
| `test_retrain.py` | `test_drift_triggers_candidate_without_promoting` | Drift → a candidate is trained with a registered version and four finite metrics, `promoted is False`, and **`model.json` is byte-identical**. The gate. |
| `test_retrain.py` | `test_promote_writes_target_without_touching_production` | `promote()` writes a loadable model to its target path and leaves the production `model.json` untouched. |

### What "hermetic" means here, and the `TRACKING_URI` monkeypatch

A hermetic test depends only on what it sets up itself. It does not read state
left behind by a previous run, another test, or a developer's machine — so it
gives the same answer on a fresh clone as it does on the laptop where it was
written.

The tests that touch MLflow all do this:

```python
monkeypatch.setattr(
    retrain, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
)
```

`tmp_path` is pytest's per-test temporary directory. Redirecting `TRACKING_URI`
there means each test gets a **brand-new, empty SQLite registry**, and gets a
fresh one on every run.

This is not decoration. The pipeline was genuinely red once for exactly this
reason: `test_promote_...` called `promote("1")` against the real registry, which
only existed in the local, gitignored `mlflow.db`. It passed on the author's
machine and failed on a fresh CI clone with *"Registered Model driftguard-demand
not found"*. The fix — visible in the test's comment — is to register the served
model into a throwaway registry first, then promote from there:

```python
mlflow.set_tracking_uri(retrain.TRACKING_URI)
mlflow.set_experiment("driftguard")  # earlier tests leave a stale active experiment id
with mlflow.start_run():
    mlflow.xgboost.log_model(load_model(), name="model",
                             registered_model_name=retrain.REGISTERED_MODEL)
```

The monkeypatch also stops tests from polluting the developer's real `mlflow.db`
with junk versions. `conftest.py` at the repo root exists solely so pytest puts
the repo root on `sys.path` and `from src import ...` resolves from anywhere.

---

## 14. File-by-file reference tour

### `src/data.py`

Loading and leak-free feature engineering.

**Constants:** `RAW_PATH` (`data/raw/hour.csv`), `TARGET = "cnt"`,
`LAG_HOURS = [1, 24, 168]`, `ROLL_WINDOW = 24`, `CALENDAR` (8 columns),
`WEATHER` (4), `LAG_FEATURES`, `ROLL_FEATURES` (2), `FEATURES` (all 17, **order
matters**), `CATEGORICAL = CALENDAR`, `NUMERICAL = WEATHER + LAG + ROLL`.

**Functions:**
- `load_raw(path=RAW_PATH) -> pd.DataFrame` — read the CSV, build `dt`, sort.
- `build_features(raw) -> pd.DataFrame` — the gap-free reindex, lags, rolling
  stats, and drops. Returns `dt` + 17 features + `cnt`.
- `chronological_split(df, train_frac=0.70, val_frac=0.15) -> (train, val, test)`
- `to_xy(df) -> (X[FEATURES], y[TARGET])`
- `load_dataset(path=RAW_PATH) -> pd.DataFrame` — `build_features(load_raw(path))`.

`python -m src.data` prints row counts, the feature list, and each split's date
range.

### `src/evaluate.py`

Metrics and the baseline.

- `regression_metrics(y_true, y_pred) -> dict[str, float]` — `rmse`, `mae`,
  `mape`, `r2`.
- `seasonal_naive_predictions(df, lag=24) -> np.ndarray` — returns `df["lag_{lag}"]`.
- `baseline_report(df) -> dict` — `naive_prev_day`, `naive_prev_week`, `best_rmse`.

### `src/train.py`

Training, MLflow logging, and the model loader used by everything else.

**Constants:** `ROOT`, `MODEL_PATH` (`models/model.json`), `TRACKING_URI`
(`sqlite:///<repo>/mlflow.db`), `EXPERIMENT = "driftguard"`,
`REGISTERED_MODEL = "driftguard-demand"`, `PARAMS` (see
[§6](#6-the-model-srctrainpy)).

- `load_model(path=MODEL_PATH) -> XGBRegressor` — the serving entry point. No
  MLflow involved.
- `train(*, save=True, register=True, n_estimators=None) -> dict`

`python -m src.train` retrains, prints the model-vs-baseline comparison, and
exits non-zero if the model loses.

### `src/schemas.py`

Pydantic v2 models: `PredictionRequest` (17 bounded fields + a Swagger example),
`PredictionResponse`, `BatchPredictionRequest` (`items`, `min_length=1`),
`BatchPredictionResponse`, `HealthResponse`.

### `src/app.py`

The FastAPI service.

**Constants:** `ROOT`, `DRIFT_SUMMARY` (`reports/drift_summary.json`),
`DRIFT_REPORT` (`reports/drift_report.html`), and the module-level `app`.

**Internals:** `_to_frame(items)`, `_predict(model, items)`, `lifespan(app)`,
`log_latency` middleware.

**Endpoints:** `GET /health`, `POST /predict`, `POST /predict/batch`,
`GET /drift`, `GET /drift-report`, plus FastAPI's free `GET /docs` and
`GET /openapi.json`.

### `src/drift.py`

Evidently drift detection.

**Constants:** `REFERENCE_PATH` (`models/reference.csv`), `REPORT_PATH`,
`SUMMARY_PATH`, `PRED_COL = "prediction"`, `NUMERICAL = data.NUMERICAL + [PRED_COL]`,
`CATEGORICAL = data.CATEGORICAL`, `DRIFT_SHARE_THRESHOLD = 0.5`,
`_DATA_DEFINITION`.

- `add_predictions(df, model=None) -> pd.DataFrame`
- `build_reference(save=True, model=None) -> pd.DataFrame`
- `load_reference() -> pd.DataFrame` — builds one if the CSV is missing.
- `compute_drift(current, reference=None, *, threshold=DRIFT_SHARE_THRESHOLD,
  model=None, save_report=True, save_summary=True) -> dict`

`python -m src.drift` rebuilds the reference and runs a self-check
(reference versus a sample of itself → near-zero drift share).

### `src/retrain.py`

The gate.

- `_splits()` — internal helper, `chronological_split(load_dataset())`.
- `production_metrics(model=None) -> dict`
- `train_candidate(register=True) -> dict` — `{run_id, version, metrics}`.
- `check_and_maybe_retrain(current_batch, *, threshold=..., save_report=True,
  save_summary=True) -> dict`
- `promote(version: str | int) -> str`

`python -m src.retrain` runs the full drifted-batch demo and prints the exact
promote command.

### `scripts/download_data.py`

- `download() -> Path` — no-ops if `data/raw/hour.csv` exists (it does; the file
  is committed). Otherwise tries `URLS` in order, unzips, extracts `hour.csv`,
  and raises `SystemExit` if every mirror fails.

### `scripts/simulate_drift.py`

- `make_indistribution_batch(n=2000, seed=1) -> pd.DataFrame` — the control.
- `make_drifted_batch() -> pd.DataFrame` — the engineered shift (see
  [§9](#9-drift-monitoring-srcdriftpy)).

`python -m scripts.simulate_drift` regenerates `reports/drift_report.html` and
`reports/drift_summary.json` and prints the share, the drifted-column count, the
prediction-drift flag, and the methods used.

### `scripts/benchmark_latency.py`

- `_percentiles(lat_ms) -> dict` — `n`, `mean`, `p50`, `p95`, `p99`, `max`.
- `_sample_payload() -> dict` — a real row from the test split.
- `bench_model(n, warmup=100) -> dict` — raw `model.predict` on a single row.
- `bench_http(url, n, warmup=50) -> dict` — `POST /predict` over loopback, using
  `urllib.request` (no `requests` dependency).

Both warm up before measuring, which matters — the first few predictions pay
one-off allocation costs that would otherwise skew p99.

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_latency --n 2000
.\.venv\Scripts\python.exe -m scripts.benchmark_latency --n 1000 --http http://127.0.0.1:8000/predict
```

Measured on an Intel i5 11th-gen, 16 GB RAM, CPU only, single row:

| Path | p50 | p95 | p99 |
|---|---|---|---|
| Raw XGBoost `predict` (model only) | 1.64 ms | 2.57 ms | 3.68 ms |
| End-to-end HTTP `POST /predict` | 12.3 ms | 28.7 ms | 38.1 ms |

Over 3,000 and 1,000 iterations respectively. These are **sequential single
requests, not a load test** — there are no concurrency or throughput numbers for
this project.

---

## 15. "How would I change X?"

### Add a feature

1. **`src/data.py`** — compute it in `build_features()` (using only past data —
   `shift` before any window), and add its name to the right group
   (`CALENDAR`/`WEATHER`/`LAG_FEATURES`/`ROLL_FEATURES`). `FEATURES` and the
   `CATEGORICAL`/`NUMERICAL` split are derived from those lists, so they update
   themselves.
2. **`src/schemas.py`** — add the field to `PredictionRequest` with sensible
   bounds, and to the `json_schema_extra` example. **The field name must match
   the feature name exactly** — `_to_frame` relies on that.
3. **Retrain** — `python -m src.train`. The old `models/model.json` expects 17
   features and will not work with 18.
4. **Rebuild the drift reference** — `python -m src.drift` (or delete
   `models/reference.csv` and let `load_reference()` rebuild it). A stale
   reference with the old column set will break `compute_drift`.
5. **Regenerate the drift report** — `python -m scripts.simulate_drift`.

**Tests that catch mistakes:** `test_no_nan_in_model_matrix` (your feature leaves
NaNs), `test_no_leakage_columns` (you added something you should not have),
`test_health` (asserts `n_features == 17` — **it will fail, and you must update
it deliberately**), `test_rolling_is_past_only` (your window includes the present).

### Change a hyperparameter

Edit `PARAMS` in `src/train.py`, then `python -m src.train`. Compare the printed
test RMSE against 50.94 and check MLflow for the full history. Note that
`src/retrain.py` imports the same `PARAMS`, so candidates change too — which is
what you want, since candidate and production should be comparable.

**Test that catches mistakes:** `test_smoke_train_produces_model_beating_naive`
fails if you make the model bad enough to lose to the baseline, and
`python -m src.train` exits non-zero for the same reason.

### Change the drift threshold

- **Dataset level:** `DRIFT_SHARE_THRESHOLD = 0.5` in `src/drift.py`. It is only
  a default — `compute_drift()` and `check_and_maybe_retrain()` both take
  `threshold=` keyword arguments, so you can override per call without editing
  the constant. Lower = more sensitive = more false alarms.
- **Per-column (0.1):** that one comes from Evidently's `DataDriftPreset`, not
  from this code. Changing it means configuring the preset in
  `Report([DataDriftPreset()])` inside `compute_drift()`.

**Tests that catch mistakes:** `test_in_distribution_no_flag` fails if you make
it so sensitive the control batch alarms; `test_simulated_drift_flag` fails if
you make it so insensitive a 60% demand surge slips through. Those two tests are
the calibration guard rails — measured share 0.000 versus 0.722 gives you plenty
of room, but not infinite room.

### Swap XGBoost for LightGBM

The blast radius is small because the model is only touched in a few places:

1. **`src/train.py`** — replace `from xgboost import XGBRegressor` with the
   LightGBM equivalent, rewrite `PARAMS` (names differ: `num_leaves` instead of
   `max_depth`, and early stopping is a callback rather than a constructor
   argument), and change `load_model()` — LightGBM does not use
   `XGBRegressor.load_model`, so both `save_model` and `load_model` need
   rewriting.
2. **`src/retrain.py`** — same import and the same `XGBRegressor(**PARAMS)`
   construction in `train_candidate()`.
3. **MLflow** — `mlflow.xgboost.log_model` → `mlflow.lightgbm.log_model`, in
   both `train()` and `train_candidate()`; `promote()` uses
   `mlflow.xgboost.load_model` too.
4. **`requirements.txt` and `requirements-serve.txt`** — swap the dependency.
   Check the resulting image size; the CUDA-dependency trap from
   [§11](#11-packaging-docker) is not unique to XGBoost.
5. **`src/app.py` and `src/drift.py`** — no changes needed. Both call
   `model.predict(df)`, which LightGBM also provides.

**Tests that catch mistakes:** `test_saved_model_loads_and_predicts_reasonably`
(the committed artifact must still load — you will need to retrain and commit a
new one), `test_smoke_train_produces_model_beating_naive`, and all of
`test_retrain.py` (which logs and loads models through MLflow).

### Add an endpoint

Add the handler to `src/app.py` with a response model in `src/schemas.py`, and a
test in `tests/test_api.py` following the `with TestClient(app) as c:` pattern —
the context-manager form is required, otherwise the lifespan handler never runs
and `app.state.model` will not exist. Reach the model via
`request.app.state.model`; never call `load_model()` inside a handler. The
latency middleware and `X-Process-Time-ms` header apply automatically. Document
it in [API.md](API.md).

If the endpoint needs anything from MLflow or Evidently, stop and reconsider:
those are deliberately absent from the serving image, and adding them would
roughly double it. The established pattern is to compute offline and have the
endpoint read the resulting file, as `/drift` does.

---

## 16. What this project deliberately does not do

Stating limits plainly is more useful than pretending they are not there — and if
you present this project, these are the things a good interviewer will probe.

- **Drift is simulated, not natural.** The dataset is 2011–2012 with no live
  stream, so `scripts/simulate_drift.py` engineers a documented shift. The
  detection is real and calibrated; the drift is manufactured.
- **The dataset is historical (2011–2012).** This proves the pipeline works. It
  cannot forecast today's bike demand in any city.
- **MAPE (27.1%) is misleading on this target.** It is dominated by low-count
  night hours. Use RMSE, MAE and R².
- **There is no feature store.** The API caller must supply `lag_1`, `lag_24`,
  `lag_168`, `roll_mean_24` and `roll_std_24`. A real streaming system would
  compute those server-side from recent history. Building one here would mean
  inventing a data stream the dataset does not have, so the honest choice was to
  leave the seam visible.
- **Latency is single-request, not load-tested.** No concurrency, throughput or
  saturation numbers exist. Do not quote the p99 as a capacity figure.
- **There is no drift history.** Only the single latest `drift_summary.json`. No
  trend line, no "drift has been climbing for a week". A small SQLite table would
  fix this; it is not built.
- **There is no authentication or rate limiting.** It is a local demo service.
  Do not expose it to a network.
- **There is no live accuracy monitoring.** Ground truth (actual rental counts)
  never arrives, so concept drift ([§9](#9-drift-monitoring-srcdriftpy)) cannot
  be detected. Only input and prediction distributions are watched.
- **Cloud deployment was removed during the handover.** This runs on localhost
  only, on port 8000. Nothing in the project needs credentials, API keys,
  environment variables, or an account of any kind.

Each of these is a scope decision with a reason, not an unfinished task. If you
extend the project, the first two that would genuinely add something are the
drift-history table (small, useful, obviously missing) and slice-level evaluation
in `check_and_maybe_retrain()` (which would turn the recommendation string from
"review the slices yourself" into actual evidence).
