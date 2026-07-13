"""Load UCI bike-share hourly data and build a leak-free feature matrix.

Key correctness choices:
- The raw data has 165 missing hours (0.94%). We reindex onto a *complete* hourly
  DatetimeIndex so that shift(k) is exactly a k-hour lag, then keep only rows that
  existed in the raw data and drop any row missing a required lag/rolling value
  (warm-up rows and rows adjacent to a gap).
- Every engineered feature uses only past rows (shift). No future leakage.
- `casual` and `registered` are dropped: they sum exactly to `cnt` (the target).
- The train/val/test split is strictly chronological (no shuffle).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "hour.csv"

TARGET = "cnt"
LAG_HOURS = [1, 24, 168]  # previous hour, previous day, previous week
ROLL_WINDOW = 24  # hours

# Columns already present in the raw data that we use as-is.
CALENDAR = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
WEATHER = ["temp", "atemp", "hum", "windspeed"]
LAG_FEATURES = [f"lag_{h}" for h in LAG_HOURS]
ROLL_FEATURES = ["roll_mean_24", "roll_std_24"]

FEATURES = CALENDAR + WEATHER + LAG_FEATURES + ROLL_FEATURES

# Split for Evidently / any code that needs to know column semantics.
CATEGORICAL = CALENDAR  # small-cardinality integer codes
NUMERICAL = WEATHER + LAG_FEATURES + ROLL_FEATURES


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Read hour.csv, build a datetime column, sort chronologically."""
    df = pd.read_csv(path, parse_dates=["dteday"])
    df["dt"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("dt").reset_index(drop=True)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a leak-free feature matrix with columns: dt + FEATURES + TARGET.

    Lags/rolling stats are computed on a complete hourly index so they are true
    time offsets; rows that can't be fully populated (warm-up, gap-adjacent) are
    dropped.
    """
    # Reindex onto a gap-free hourly index so shift(k) == k hours.
    full_idx = pd.date_range(raw["dt"].min(), raw["dt"].max(), freq="h")
    s = raw.set_index("dt").reindex(full_idx)
    s.index.name = "dt"

    cnt = s[TARGET]
    for h in LAG_HOURS:
        s[f"lag_{h}"] = cnt.shift(h)
    # Rolling over the *past* 24h, excluding the current hour (shift(1) first).
    # min_periods=ROLL_WINDOW forces a full, contiguous window (NaN near gaps).
    past = cnt.shift(1)
    s["roll_mean_24"] = past.rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).mean()
    s["roll_std_24"] = past.rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).std()

    # Keep only real observations (drop synthetic gap rows), then drop any row
    # still missing a feature or the target.
    s = s[s["instant"].notna()]
    s = s.reset_index()
    keep = ["dt"] + FEATURES + [TARGET]
    return s[keep].dropna().reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-ordered rows into train/val/test with no shuffle."""
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    train = df.iloc[:i_train].reset_index(drop=True)
    val = df.iloc[i_train:i_val].reset_index(drop=True)
    test = df.iloc[i_val:].reset_index(drop=True)
    return train, val, test


def to_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a feature frame into (X[FEATURES], y[TARGET])."""
    return df[FEATURES], df[TARGET]


def load_dataset(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Convenience: raw file -> engineered, leak-free feature frame."""
    return build_features(load_raw(path))


if __name__ == "__main__":
    data = load_dataset()
    tr, va, te = chronological_split(data)
    print(f"engineered rows: {len(data)}  features: {len(FEATURES)}")
    print(f"feature columns: {FEATURES}")
    for name, part in [("train", tr), ("val", va), ("test", te)]:
        print(
            f"{name:5s} n={len(part):6d}  "
            f"{part['dt'].min()} -> {part['dt'].max()}"
        )
