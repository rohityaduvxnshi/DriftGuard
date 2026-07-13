"""Phase 1 acceptance: leak-free features + strictly chronological split."""

import pandas as pd

from src import data


def _engineered():
    return data.load_dataset()


def test_no_nan_in_model_matrix():
    df = _engineered()
    X, y = data.to_xy(df)
    assert not X.isna().any().any(), "feature matrix has NaNs after warm-up drop"
    assert not y.isna().any(), "target has NaNs"


def test_no_leakage_columns():
    # casual + registered sum exactly to cnt, so they must never be features.
    assert "casual" not in data.FEATURES
    assert "registered" not in data.FEATURES
    assert "cnt" not in data.FEATURES  # target is not a feature


def test_split_strictly_time_ordered():
    tr, va, te = data.chronological_split(_engineered())
    assert tr["dt"].max() < va["dt"].min()
    assert va["dt"].max() < te["dt"].min()
    # No shuffle: each split is itself sorted by time.
    for part in (tr, va, te):
        assert part["dt"].is_monotonic_increasing


def test_lag_features_match_raw_by_hand():
    raw = data.load_raw().set_index("dt")["cnt"]
    df = _engineered()
    # Pick a mid-frame row (well past warm-up, unlikely near a boundary).
    row = df.iloc[len(df) // 2]
    t = row["dt"]
    for h in data.LAG_HOURS:
        expected = raw.loc[t - pd.Timedelta(hours=h)]
        assert row[f"lag_{h}"] == expected, f"lag_{h} mismatch at {t}"


def test_rolling_is_past_only():
    # roll_mean_24 at time t must equal the mean of raw cnt over t-24h .. t-1h.
    raw = data.load_raw().set_index("dt")["cnt"]
    df = _engineered()
    row = df.iloc[len(df) // 2]
    t = row["dt"]
    # Window is t-24h .. t-1h inclusive: 24 past hours, current hour excluded.
    window = raw.loc[t - pd.Timedelta(hours=24) : t - pd.Timedelta(hours=1)]
    assert len(window) == 24
    assert abs(row["roll_mean_24"] - window.mean()) < 1e-9
