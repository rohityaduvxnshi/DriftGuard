"""Train the XGBoost demand model, log to MLflow, save models/model.json.

MLflow runs against a local SQLite backend (mlflow.db) with artifacts under
mlruns/ — no remote tracking server (free-tier constraint, see CLAUDE.md §5).
"""

from __future__ import annotations

from pathlib import Path

from xgboost import XGBRegressor

from src import data

# NOTE: mlflow (and src.evaluate) are imported lazily inside train() so the serving
# path (app -> load_model) never pulls mlflow or evidently — the two heavy deps.
# XGBRegressor still needs scikit-learn/scipy, so those stay in the runtime image.

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.json"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "driftguard"
REGISTERED_MODEL = "driftguard-demand"

# CPU-only, fast on tabular data. Early stopping picks the tree count on val.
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


def load_model(path: Path | str = MODEL_PATH) -> XGBRegressor:
    """Load a saved XGBoost model for serving/evaluation."""
    model = XGBRegressor()
    model.load_model(str(path))
    return model


def train(
    *, save: bool = True, register: bool = True, n_estimators: int | None = None
) -> dict:
    """Train on the chronological train split, evaluate on test, log to MLflow.

    `n_estimators` override keeps the CI smoke test tiny/fast.
    """
    import mlflow
    import mlflow.xgboost

    from src.evaluate import baseline_report, regression_metrics

    params = dict(PARAMS)
    if n_estimators is not None:
        params["n_estimators"] = n_estimators

    df = data.load_dataset()
    tr, va, te = data.chronological_split(df)
    X_tr, y_tr = data.to_xy(tr)
    X_va, y_va = data.to_xy(va)
    X_te, y_te = data.to_xy(te)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    model = XGBRegressor(**params)
    with mlflow.start_run() as run:
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        metrics = regression_metrics(y_te, model.predict(X_te))
        baseline = baseline_report(te)

        mlflow.log_params(params)
        mlflow.log_param("best_iteration", int(model.best_iteration))
        mlflow.log_param("n_features", len(data.FEATURES))
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_metrics(
            {
                "naive_prev_day_rmse": baseline["naive_prev_day"]["rmse"],
                "naive_prev_week_rmse": baseline["naive_prev_week"]["rmse"],
                "baseline_best_rmse": baseline["best_rmse"],
            }
        )
        mlflow.xgboost.log_model(
            model,
            name="model",
            input_example=X_te.iloc[:2],
            registered_model_name=REGISTERED_MODEL if register else None,
        )

        if save:
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(MODEL_PATH)

        run_id = run.info.run_id

    beats = metrics["rmse"] < baseline["best_rmse"]
    return {
        "run_id": run_id,
        "best_iteration": int(model.best_iteration),
        "metrics": metrics,
        "baseline": baseline,
        "beats_baseline": beats,
    }


if __name__ == "__main__":
    result = train()
    m, b = result["metrics"], result["baseline"]
    print(f"\nMLflow run: {result['run_id']}  (best_iteration={result['best_iteration']})")
    print(f"XGBoost test:  RMSE={m['rmse']:.2f}  MAE={m['mae']:.2f}  "
          f"MAPE={m['mape']:.1f}%  R2={m['r2']:.4f}")
    print(f"Naive prev-day  RMSE={b['naive_prev_day']['rmse']:.2f}")
    print(f"Naive prev-week RMSE={b['naive_prev_week']['rmse']:.2f}")
    verdict = "BEATS" if result["beats_baseline"] else "DOES NOT BEAT"
    print(f"=> XGBoost {verdict} the best seasonal-naive baseline "
          f"({m['rmse']:.2f} vs {b['best_rmse']:.2f})")
    if not result["beats_baseline"]:
        raise SystemExit("Model does not beat naive baseline — investigate before proceeding.")
