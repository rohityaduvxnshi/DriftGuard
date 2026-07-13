"""Phase 5 acceptance: drift triggers a registered candidate, never auto-promotes."""

import hashlib

import mlflow
import mlflow.xgboost
from xgboost import XGBRegressor

from src import retrain
from src.train import load_model
from scripts.simulate_drift import make_drifted_batch, make_indistribution_batch


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_no_drift_no_trigger():
    before = _hash(retrain.MODEL_PATH)
    r = retrain.check_and_maybe_retrain(
        make_indistribution_batch(), save_report=False, save_summary=False
    )
    assert r["triggered"] is False
    assert r["promoted"] is False
    assert _hash(retrain.MODEL_PATH) == before  # served model untouched


def test_drift_triggers_candidate_without_promoting(monkeypatch, tmp_path):
    # Register the candidate into a throwaway registry (don't pollute mlflow.db).
    monkeypatch.setattr(
        retrain, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    )
    before = _hash(retrain.MODEL_PATH)
    r = retrain.check_and_maybe_retrain(
        make_drifted_batch(), save_report=False, save_summary=False
    )
    assert r["triggered"] is True
    assert r["candidate"]["version"] is not None  # registered a new version
    assert set(r["candidate"]["metrics"]) == {"rmse", "mae", "mape", "r2"}
    assert r["production"]["metrics"]["rmse"] > 0
    assert r["promoted"] is False
    # CRITICAL: the served model must be byte-identical until an explicit promote.
    assert _hash(retrain.MODEL_PATH) == before


def test_promote_writes_target_without_touching_production(monkeypatch, tmp_path):
    prod_path = retrain.MODEL_PATH  # real production model
    before = _hash(prod_path)
    # Hermetic: fresh checkouts (CI) have no local mlflow.db, so register the
    # served model as v1 in a throwaway registry and promote from there.
    monkeypatch.setattr(
        retrain, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(retrain.TRACKING_URI)
    mlflow.set_experiment("driftguard")  # earlier tests leave a stale active experiment id
    with mlflow.start_run():
        mlflow.xgboost.log_model(
            load_model(), name="model", registered_model_name=retrain.REGISTERED_MODEL
        )
    target = tmp_path / "promoted.json"
    monkeypatch.setattr(retrain, "MODEL_PATH", target)

    retrain.promote("1")

    assert target.exists()
    reloaded = XGBRegressor()
    reloaded.load_model(str(target))  # loads and is usable
    assert _hash(prod_path) == before  # production model.json untouched
