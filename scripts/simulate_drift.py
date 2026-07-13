"""Produce a drifted serving batch and generate the Evidently drift report.

Drift is ENGINEERED, not natural: the dataset is 2011–2012 with no live stream
(CLAUDE.md §5/§8). We take a real, genuinely-later window (the chronological test
split — unseen data) and apply a documented distribution shift — a warmer/drier
weather regime plus a ~60% demand surge — to emulate what production monitoring
would catch. `make_indistribution_batch` gives the control case (no drift).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import data, drift


def make_indistribution_batch(n: int = 2000, seed: int = 1) -> pd.DataFrame:
    """Control case: a batch drawn from the training distribution (no drift)."""
    ref = drift.load_reference()
    return ref.sample(min(n, len(ref)), random_state=seed)[data.FEATURES].reset_index(drop=True)


def make_drifted_batch() -> pd.DataFrame:
    """A drifted batch: later window + weather-regime shift + demand surge."""
    _, _, te = data.chronological_split(data.load_dataset())
    cur = te[data.FEATURES].copy().reset_index(drop=True)
    # warmer, drier, windier regime (dataset-normalized [0,1])
    cur["temp"] = np.clip(cur["temp"] + 0.25, 0, 1)
    cur["atemp"] = np.clip(cur["atemp"] + 0.25, 0, 1)
    cur["hum"] = np.clip(cur["hum"] - 0.25, 0, 1)
    cur["windspeed"] = np.clip(cur["windspeed"] + 0.20, 0, 1)
    # ridership surge: scale the count-derived history features
    for c in ["lag_1", "lag_24", "lag_168", "roll_mean_24", "roll_std_24"]:
        cur[c] = cur[c] * 1.6
    return cur


if __name__ == "__main__":
    summary = drift.compute_drift(make_drifted_batch(), save_report=True, save_summary=True)
    print(
        f"drift_share={summary['drift_share']:.3f}  "
        f"dataset_drift={summary['dataset_drift']}  "
        f"drifted={summary['n_drifted_columns']}/{summary['n_columns']}  "
        f"prediction_drift={summary['prediction_drift']['drifted']}"
    )
    print("methods used:", summary["methods_used"])
    print("HTML report:", drift.REPORT_PATH)
