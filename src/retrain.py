"""Gated retraining trigger.

When drift crosses the threshold we train a *candidate* on a fresher/larger data
window, evaluate it on the held-out test set, and register it as a NEW MLflow
version — but we do NOT change the served model. Auto-deploying an unvetted model
is bad MLOps: a candidate can look better on aggregate metrics while regressing on
a slice, or the drift itself may be a data-quality bug rather than a real shift.
Promotion (`promote()`) is a separate, explicit step that swaps models/model.json.
"""

from __future__ import annotations

import mlflow
import mlflow.xgboost
import pandas as pd
from mlflow import MlflowClient
from xgboost import XGBRegressor

from src import data, drift
from src.evaluate import regression_metrics
from src.train import (
    MODEL_PATH,
    PARAMS,
    REGISTERED_MODEL,
    TRACKING_URI,
    load_model,
)


def _splits():
    df = data.load_dataset()
    return data.chronological_split(df)


def production_metrics(model=None) -> dict:
    """Test-set metrics of the currently-served model (models/model.json)."""
    _, _, te = _splits()
    X_te, y_te = data.to_xy(te)
    model = model or load_model()
    return regression_metrics(y_te, model.predict(X_te))


def train_candidate(register: bool = True) -> dict:
    """Train a candidate on train+val (fresher window), evaluate on test, register.

    A 10% tail of the combined window is held out purely for early stopping; the
    test set stays untouched so candidate vs production is apples-to-apples.
    """
    tr, va, te = _splits()
    fit = pd.concat([tr, va]).reset_index(drop=True)  # time-ordered, most recent data
    k = int(len(fit) * 0.90)
    X_fit, y_fit = data.to_xy(fit.iloc[:k])
    X_es, y_es = data.to_xy(fit.iloc[k:])
    X_te, y_te = data.to_xy(te)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("driftguard")

    model = XGBRegressor(**PARAMS)
    with mlflow.start_run(run_name="retrain-candidate") as run:
        model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        metrics = regression_metrics(y_te, model.predict(X_te))

        mlflow.set_tag("stage", "candidate")
        mlflow.log_param("train_window", "train+val")
        mlflow.log_param("n_fit_rows", len(X_fit))
        mlflow.log_metrics({f"test_{k_}": v for k_, v in metrics.items()})

        info = mlflow.xgboost.log_model(
            model,
            name="model",
            input_example=X_te.iloc[:2],
            registered_model_name=REGISTERED_MODEL if register else None,
        )
        run_id = run.info.run_id

    version = getattr(info, "registered_model_version", None)
    if version is None and register:
        client = MlflowClient(tracking_uri=TRACKING_URI)
        version = max(
            int(v.version)
            for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'")
        )
    return {"run_id": run_id, "version": version, "metrics": metrics}


def check_and_maybe_retrain(
    current_batch: pd.DataFrame,
    *,
    threshold: float = drift.DRIFT_SHARE_THRESHOLD,
    save_report: bool = True,
    save_summary: bool = True,
) -> dict:
    """Drift-gated retraining. Trains+registers a candidate on drift; never promotes."""
    model = load_model()
    summary = drift.compute_drift(
        current_batch,
        threshold=threshold,
        model=model,
        save_report=save_report,
        save_summary=save_summary,
    )
    if not summary["dataset_drift"]:
        return {"triggered": False, "drift_share": summary["drift_share"], "promoted": False}

    prod = production_metrics(model=model)
    candidate = train_candidate(register=True)
    improved = candidate["metrics"]["rmse"] < prod["rmse"]
    return {
        "triggered": True,
        "drift_share": summary["drift_share"],
        "production": {"metrics": prod},
        "candidate": candidate,
        "candidate_improves_rmse": improved,
        "promoted": False,  # ALWAYS false — promotion is a separate manual step
        "recommendation": (
            f"Candidate v{candidate['version']} test RMSE "
            f"{candidate['metrics']['rmse']:.2f} vs production {prod['rmse']:.2f}. "
            + ("Review the drift report and promote if the gain holds across slices."
               if improved else
               "Candidate does NOT improve RMSE — do not promote; investigate the drift.")
        ),
    }


def promote(version: str | int) -> str:
    """Explicit human-gated promotion: swap models/model.json to a registry version."""
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.xgboost.load_model(f"models:/{REGISTERED_MODEL}/{version}")
    model.save_model(str(MODEL_PATH))
    return f"Promoted {REGISTERED_MODEL} v{version} -> {MODEL_PATH}"


if __name__ == "__main__":
    from scripts.simulate_drift import make_drifted_batch

    result = check_and_maybe_retrain(make_drifted_batch())
    if not result["triggered"]:
        print(f"No drift (share={result['drift_share']:.3f}). No retraining.")
    else:
        print(f"DRIFT (share={result['drift_share']:.3f}) -> candidate trained.")
        print(result["recommendation"])
        print(f"Served model UNCHANGED. To promote: python -c "
              f"\"from src.retrain import promote; print(promote({result['candidate']['version']}))\"")
