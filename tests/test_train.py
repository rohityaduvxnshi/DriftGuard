"""Phase 2 acceptance: saved model loads/predicts + smoke train beats naive."""

import numpy as np

from src import data, train
from src.evaluate import baseline_report, regression_metrics, seasonal_naive_predictions


def test_evaluate_helpers():
    y = np.array([10.0, 20.0, 30.0])
    perfect = regression_metrics(y, y)
    assert perfect["rmse"] == 0.0
    assert perfect["mape"] == 0.0
    assert perfect["r2"] == 1.0
    # seasonal-naive is exactly the lag column
    df = data.load_dataset().head(200)
    assert np.array_equal(seasonal_naive_predictions(df, 24), df["lag_24"].to_numpy())


def test_saved_model_loads_and_predicts_reasonably():
    """The baked model.json must load and reproduce good test-set accuracy."""
    model = train.load_model()
    df = data.load_dataset()
    _, _, te = data.chronological_split(df)
    X_te, y_te = data.to_xy(te)
    preds = model.predict(X_te)
    assert preds.shape == (len(te),)
    assert np.all(np.isfinite(preds))
    rmse = regression_metrics(y_te, preds)["rmse"]
    baseline = baseline_report(te)["best_rmse"]
    # Loaded-from-disk model still beats naive (confirms serving parity).
    assert rmse < baseline


def test_smoke_train_produces_model_beating_naive(monkeypatch, tmp_path):
    """Tiny, hermetic training run — also the CI smoke test."""
    monkeypatch.setattr(train, "TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    result = train.train(save=False, register=False, n_estimators=40)
    assert set(result["metrics"]) == {"rmse", "mae", "mape", "r2"}
    assert all(np.isfinite(v) for v in result["metrics"].values())
    assert result["beats_baseline"] is True
