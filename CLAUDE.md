# CLAUDE.md — DriftGuard context & changelog

> **Instruction to self:** Read this file at the start of every session. Update
> **Current Status** and the **Changelog** before ending any session that changed
> the project. This is the single source of truth for project state.

---

## 1. Project Overview

DriftGuard is an end-to-end demand-forecasting **service** (not a notebook) for
**UCI bike-share hourly demand**. Raw `hour.csv` → leak-free feature engineering
(calendar + weather + lags + rolling stats) → XGBoost regressor tracked in MLflow
→ FastAPI serving (`/predict`, `/predict/batch`, `/health`, `/drift`) → Evidently
drift monitoring → **gated** retraining candidate (no blind auto-deploy) → Docker
→ GitHub Actions CI → Fly.io behind Caddy at `driftguard.dash-board.in`. It exists
as an MLOps portfolio piece proving production **ownership** of a model — serving,
monitoring, and a defensible retraining story — not just training.

---

## 2. Architecture & Stack

Component → tool:

- **Data/features:** pandas, numpy — `src/data.py`
- **Model:** XGBoost `XGBRegressor` — `src/train.py`, saved to `models/model.json`
- **Tracking:** MLflow local — SQLite backend (`sqlite:///mlflow.db`) + `mlruns/` artifacts
- **Serving:** FastAPI + uvicorn, Pydantic v2 — `src/app.py`, `src/schemas.py`
- **Drift:** Evidently `DataDriftPreset` — `src/drift.py`, `reports/drift_report.html`
- **Retrain:** gated candidate registration — `src/retrain.py`
- **Container:** Docker (`python:3.12-slim`), `docker-compose` local dev only
- **CI:** GitHub Actions — `.github/workflows/ci.yml`
- **Deploy:** Fly.io (scale-to-zero) + Caddy reverse-proxy on the Windows VPS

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

---

## 3. Current Status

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
  ~485). 4 tests pass.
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
  model.json + drift report, uvicorn on $PORT), `docker-compose.yml`,
  `requirements-serve.txt` (lean: no mlflow/evidently). **Measured image size:
  740 MB** (first build was 1.73 GB — the regular xgboost manylinux wheel drags
  ~400 MB of nvidia/nccl CUDA deps; serve image now pins `xgboost-cpu`, same
  `import xgboost`, identical predictions). `docker run` verified: `/health`,
  `/predict` (420.19, ~5 ms in-container), `/drift` all OK.
- **Phase 7 — CI/CD: ✅ COMPLETE (live run green 2026-07-13).**
  `.github/workflows/ci.yml`: install → ruff → download data → pytest → training
  smoke test → `docker build` (sequential; any failure blocks). First live run was
  genuinely RED — the promote test depended on the local gitignored `mlflow.db`
  (see changelog v1.1) — which also proved red-on-failure blocking; green after
  making the test hermetic.
- **Phase 8 — Deploy: ✅ AUTHORED (not deployed).** `fly.toml` (scale-to-zero),
  `.github/workflows/keepalive.yml` (cron `/health` ping), `projects.config.entry.json`
  (ready to merge). Caddy block + rollback + drift-report choice recorded in §7.
  Live `fly deploy`, DNS, and the projects.config merge are the deploy session's work.
- **Phase 9 — Benchmarks + docs: ✅ COMPLETE.** `scripts/benchmark_latency.py`;
  measured latency (i5 11th-gen, single row): **model-only p50 1.64 / p95 2.57 /
  p99 3.68 ms**; **HTTP /predict p50 12.3 / p95 28.7 / p99 38.1 ms**. Honest README
  written (problem→decisions→metrics-vs-baseline→limitations→next).

**2026-07-13 session:** pushed to GitHub (repo `rohityaduvxnshi/DriftGuard`), CI
green after a hermetic-test fix, Docker image built (740 MB) and container-verified.
flyctl installed to `~\.fly\bin\flyctl.exe` but **not authenticated** — permission
sandbox blocked running it, and `fly auth login` needs the user's browser anyway.

**Remaining work (needs the user):** `fly launch`/`fly deploy` (Fly account login),
DNS + Caddy block on the VPS (SSH key), projects.config merge, keep-alive enable,
and pinning the verified rollback command.

---

## 4. Repository Map

```
CLAUDE.md              # this file — context/changelog/deploy record
README.md              # honest write-up (real numbers land Phase 9)
requirements.txt       # pinned direct deps
.gitignore .dockerignore
data/raw/              # hour.csv (gitignored; fetched by download script)
src/
  data.py              # load + leak-free feature engineering
  train.py             # training + MLflow logging + registry
  evaluate.py          # metrics + seasonal-naive baseline comparison
  drift.py             # Evidently drift detection + HTML report
  retrain.py           # gated retraining trigger
  schemas.py           # Pydantic request/response models
  app.py               # FastAPI app
models/model.json      # trained XGBoost model, baked into image
reports/drift_report.html
scripts/
  download_data.py     # fetch UCI hour.csv
  benchmark_latency.py # p50/p95/p99
  simulate_drift.py    # drifted serving batch for the demo
tests/                 # test_data / test_train / test_api / test_drift
.github/workflows/ci.yml
Dockerfile docker-compose.yml fly.toml
```
(Files appear as their phase lands; see Repository Map updates in the changelog.)

---

## 5. Key Decisions & Trade-offs

- **2026-07-03 — XGBoost over LightGBM.** Matches the resume line; CPU-native on
  tabular data; gradient boosting is fast on the target i5 with no GPU.
- **2026-07-03 — XGBoost 3.3.0 / MLflow 3.14.0 (not the spec's suggested 2.x).**
  The resolver picked current majors that install cleanly with numpy 2.5 /
  Evidently 0.7. Our API usage (XGBRegressor train/save/load; MLflow
  log-params/metrics/model + registry) is stable across the 2.x→3.x bump.
  Deviation recorded per the spec's "record any deviation" rule.
- **2026-07-03 — Model baked into the Docker image** (`COPY models/model.json`)
  instead of pulled from a remote MLflow server. Free-tier constraint: a remote
  tracking server is unnecessary infra for this demo; the container serves with
  no external artifact store.
- **2026-07-03 — Drift is engineered, not natural.** The UCI dataset covers only
  2011–2012, so there is no live data stream to drift. `simulate_drift.py`
  produces a shifted batch to demonstrate detection honestly.
- **2026-07-03 — Backend off-VPS on Fly.io.** DriftGuard is a Linux Docker
  service; running it on the Windows VPS needs WSL2/Hyper-V and burns VPS
  resources. Established pattern: heavy backend on Fly.io, VPS is the HTTPS edge
  via Caddy reverse-proxy only.
- **2026-07-03 — Postgres/Neon skipped.** Spec marks it optional; SQLite/local
  files cover drift + retrain history for the demo. Add only if a historical
  dashboard needs it.
- **2026-07-03 — Evidently drift-share extraction.** Use `DataDriftPreset`; read
  `DriftedColumnsCount.value.share` from `snapshot.dict()` and compare to a
  configurable threshold. See §8 for the auto-selected statistical tests.
- **2026-07-13 — `xgboost-cpu` in the serve image (not the regular wheel).** The
  regular xgboost 3.3.0 manylinux wheel depends on ~400 MB of nvidia/nccl CUDA
  libraries the CPU-only Fly instance can never use; it pushed the image to
  1.73 GB. `xgboost-cpu==3.3.0` is the official CPU-only build of the same
  package (`import xgboost` unchanged, predictions byte-identical). Image:
  740 MB. Training/dev keeps the regular wheel in `requirements.txt` — the
  split only exists in `requirements-serve.txt`.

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
  `test_api.py` (4 pass); live uvicorn smoke-tested.
- **v0.5 — 2026-07-03 — Phase 4 drift monitoring.** `src/drift.py` (Evidently 0.7.21
  DataDriftPreset, data+prediction drift, HTML report + JSON summary),
  `scripts/simulate_drift.py`, `/drift` + `/drift-report` endpoints, reference
  snapshot. Threshold 0.5 cleanly separates in-dist (0.000) from drifted (0.722).
  `test_drift.py` (5 API+drift pass). Exact tests recorded in §8.
- **v0.6 — 2026-07-03 — Phase 5 gated retraining.** `src/retrain.py`:
  `check_and_maybe_retrain` (drift-gated candidate training + MLflow registration,
  no auto-promote), `promote()` (explicit swap). `test_retrain.py` (3 pass).
- **v0.7 — 2026-07-03 — Phase 6 Docker (authored).** `Dockerfile` (slim, non-root,
  lean serve deps), `docker-compose.yml`, `requirements-serve.txt`. Made train.py's
  mlflow import lazy so serving excludes mlflow/evidently. Runtime deps validated
  via a serve-only venv (full API works). Not built here — no Docker installed.
- **v0.8 — 2026-07-03 — Phase 7 CI.** `.github/workflows/ci.yml` (ruff → pytest →
  smoke-train → docker build). Steps validated locally; live GH run deferred to push.
- **v0.9 — 2026-07-03 — Phase 8 deploy config (authored).** `fly.toml`,
  `keepalive.yml`, `projects.config.entry.json`; §7 filled with Caddy block, DNS,
  drift-report choice, rollback. Live deploy deferred (needs user creds/VPS/DNS).
- **v1.0 — 2026-07-03 — Phase 9 benchmarks + docs; local build complete.**
  `scripts/benchmark_latency.py` + measured p50/p95/p99 (model 1.64/2.57/3.68 ms;
  HTTP 12.3/28.7/38.1 ms). Honest README with real metrics-vs-baseline and a
  limitations section. 19 tests green. All local phases done; only the hands-on
  deploy session remains.
- **v1.1 — 2026-07-13 — First push, CI green, Docker built + verified.** Pushed to
  `rohityaduvxnshi/DriftGuard`. First CI run RED: `test_promote_...` called
  `promote("1")` against the real registry, which only exists in the local
  gitignored `mlflow.db` — fresh CI clones have no registry ("Registered Model
  driftguard-demand not found"; masked locally, reproduced via fresh clone). Fixed
  by registering the served model into a throwaway per-test registry (same
  monkeypatch pattern as the sibling tests); second run GREEN — the red run
  doubles as the "CI fails on failure" verification. Docker: first build 1.73 GB
  → `xgboost-cpu` in `requirements-serve.txt` → **740 MB**; container verified
  (`/health`, `/predict` 420.19 @ ~5 ms, `/drift`). flyctl installed (not
  authenticated). 19 tests green.

---

## 7. Deployment (dash-board.in)

> Status: **CONFIG AUTHORED, NOT DEPLOYED.** `fly.toml`, keep-alive workflow, and
> the `projects.config.entry.json` snippet exist. Live `fly deploy` + Caddy/DNS +
> the projects.config merge are deferred to a hands-on session with the user
> (needs Fly account, VPS SSH key `~/.ssh/dashboard_vps`, DNS access, and the real
> monorepo `projects.config.json`).

- **Subdomain:** `driftguard.dash-board.in`
- **Backend host:** Fly.io (scale-to-zero, `fly.toml`: shared-cpu-1x / 1GB /
  internal_port 8080 / `/health` check). Live URL: _TBD `*.fly.dev` on `fly launch`_.
- **Deploy:** `fly launch` (first time; may assign a unique app name → update
  `fly.toml`), then `fly deploy` to redeploy. Image builds from `Dockerfile`.
- **Env vars:** none required to serve (model + drift report baked in). Fly sets
  routing; app listens on `$PORT` (default 8080).
- **Caddy block** (add to the VPS Caddyfile, per-subdomain auto-HTTPS; deploy via
  the existing zip→scp→Expand-Archive pattern with SSH key `~/.ssh/dashboard_vps`,
  then reload Caddy):
  ```caddy
  driftguard.dash-board.in {
      reverse_proxy https://<app>.fly.dev {
          header_up Host {upstream_hostport}
      }
  }
  ```
- **DNS:** add an A/CNAME for `driftguard.dash-board.in` per the existing subdomain
  convention (points at the VPS running Caddy).
- **Drift report:** served by **FastAPI at `/drift-report`** (chosen over pushing a
  static copy to the VPS — simpler, one source of truth; the HTML is baked into the
  image). Reachable at `driftguard.dash-board.in/drift-report` through Caddy.
- **Keep-alive:** `.github/workflows/keepalive.yml` cron pings `/health` every
  ~10 min (UptimeRobot is an equivalent alternative). Enable after deploy.
- **Rollback:** `fly releases` to list, then `fly releases rollback` (or
  `fly deploy --image <previous-image-ref>`). _Exact command to be verified and
  pinned here on first deploy._
- **projects.config.json:** merge `projects.config.entry.json` into the monorepo's
  file, matching the existing entries' schema, then commit there.

---

## 8. Known Issues & Limitations

- **Drift is simulated** for the demo — the dataset has no live stream (2011–2012
  only), so `simulate_drift.py` engineers a drifted batch.
- **Dataset is historical (2011–2012)** — the model is a demonstration of the
  MLOps pipeline, not a live forecaster.
- **Free-tier cold starts** (~30–60s) on Fly scale-to-zero wake; mitigated by
  keep-alive, not eliminated.
- **MAPE (27.1%) reads high vs R² 0.943.** MAPE is dominated by low-count night
  hours (cnt as low as 1), where a tiny absolute error is a large percentage.
  RMSE/MAE/R² are the meaningful accuracy metrics here; MAPE is reported for
  completeness, not as the headline.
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

All local phases (0–9) are complete. Push, CI, and the Docker build/run landed
2026-07-13. Remaining work is the **hands-on deploy session** with the user:

- [x] `docker build` the image — **740 MB** (2026-07-13; `xgboost-cpu` serve wheel).
- [x] Run the container and confirm `/health` — verified, plus `/predict` + `/drift`.
- [x] Push to GitHub; CI green (first run genuinely red → fixed → green, which
      also verified red-on-failure blocking).
- [ ] `fly auth login` (user), then `fly launch` / `fly deploy`; record the
      assigned `*.fly.dev` URL. flyctl is installed at `~\.fly\bin\flyctl.exe`.
- [ ] Add the Caddy block + DNS on the VPS; verify `https://driftguard.dash-board.in/health`.
- [ ] Enable the keep-alive cron; verify a cold start warms.
- [ ] Verify and pin the exact `fly releases rollback` command.
- [ ] Merge `projects.config.entry.json` into the monorepo `projects.config.json`.
- [ ] (Optional) drift-history store; feature store for server-side lag computation;
      concurrency/load testing.
