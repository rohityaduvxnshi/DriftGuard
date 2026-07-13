"""Evidently drift detection (data + prediction drift) and HTML report.

Evidently 0.7.21 API (introspected — see CLAUDE.md §8):
  Report([DataDriftPreset()]).run(current, reference) -> Snapshot
  snapshot.dict()["metrics"] holds DriftedColumnsCount (share/count) + one
  ValueDrift per column. Per-column tests are auto-selected by column type and
  batch size; the methods actually used are recorded in the returned summary.

The reference is the training feature distribution plus the model's predictions
on it, so a single report covers both data drift (features) and prediction drift
(the `prediction` column).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from src import data
from src.train import load_model

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "models" / "reference.csv"  # baked-in serving artifact
REPORT_PATH = ROOT / "reports" / "drift_report.html"
SUMMARY_PATH = ROOT / "reports" / "drift_summary.json"

PRED_COL = "prediction"
NUMERICAL = data.NUMERICAL + [PRED_COL]
CATEGORICAL = data.CATEGORICAL
DRIFT_SHARE_THRESHOLD = 0.5  # flag dataset drift when >= this share of columns drift

_DATA_DEFINITION = DataDefinition(
    numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL
)


def add_predictions(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Return a copy of df with a `prediction` column from the served model."""
    model = model or load_model()
    out = df.copy()
    out[PRED_COL] = [max(0.0, float(p)) for p in model.predict(out[data.FEATURES])]
    return out


def build_reference(save: bool = True, model=None) -> pd.DataFrame:
    """Reference = training features + model predictions on them."""
    tr, _, _ = data.chronological_split(data.load_dataset())
    ref = add_predictions(tr[data.FEATURES], model=model)
    if save:
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        ref.to_csv(REFERENCE_PATH, index=False)
    return ref


def load_reference() -> pd.DataFrame:
    if not REFERENCE_PATH.exists():
        return build_reference(save=True)
    return pd.read_csv(REFERENCE_PATH)


def compute_drift(
    current: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    *,
    threshold: float = DRIFT_SHARE_THRESHOLD,
    model=None,
    save_report: bool = True,
    save_summary: bool = True,
) -> dict:
    """Run drift detection; return a JSON-able summary and (optionally) write HTML."""
    reference = load_reference() if reference is None else reference
    model = model or load_model()

    cur = current if PRED_COL in current.columns else add_predictions(current, model)
    cols = data.FEATURES + [PRED_COL]

    ref_ds = Dataset.from_pandas(reference[cols], data_definition=_DATA_DEFINITION)
    cur_ds = Dataset.from_pandas(cur[cols], data_definition=_DATA_DEFINITION)

    snapshot = Report([DataDriftPreset()]).run(cur_ds, ref_ds)

    share = count = None
    per_column: dict[str, dict] = {}
    for m in snapshot.dict()["metrics"]:
        name = m["metric_name"]
        if name.startswith("DriftedColumnsCount"):
            share = float(m["value"]["share"])
            count = int(m["value"]["count"])
        elif name.startswith("ValueDrift"):
            c = m["config"]
            per_column[c["column"]] = {
                "method": c["method"],
                "score": float(m["value"]),
                "threshold": float(c["threshold"]),
                "drifted": float(m["value"]) >= float(c["threshold"]),
            }

    drifted_cols = [c for c, v in per_column.items() if v["drifted"]]
    pred = per_column.get(PRED_COL, {})
    methods_used = sorted({v["method"] for v in per_column.values()})
    try:
        report_rel = str(REPORT_PATH.relative_to(ROOT))
    except ValueError:  # monkeypatched to a tmp dir in tests
        report_rel = REPORT_PATH.name

    summary = {
        "n_current": int(len(cur)),
        "n_reference": int(len(reference)),
        "n_columns": len(per_column),
        "drift_share": share,
        "n_drifted_columns": count,
        "threshold": threshold,
        "dataset_drift": bool(share is not None and share >= threshold),
        "prediction_drift": {
            "drifted": bool(pred.get("drifted", False)),
            "method": pred.get("method"),
            "score": pred.get("score"),
            "threshold": pred.get("threshold"),
        },
        "drifted_columns": drifted_cols,
        "methods_used": methods_used,
        "report_path": report_rel,
        "per_column": per_column,
    }

    if save_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(REPORT_PATH))
    if save_summary:
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_reference(save=True)
    ref = load_reference()
    # sanity: reference vs a sample of itself should show ~no drift
    s = compute_drift(ref.sample(min(2000, len(ref)), random_state=0), save_report=False)
    print(f"self-check drift_share={s['drift_share']:.3f} dataset_drift={s['dataset_drift']}")
