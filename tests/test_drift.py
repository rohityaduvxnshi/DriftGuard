"""Phase 4 acceptance: no false alarm in-distribution, flag on simulated drift."""

from src import drift
from scripts.simulate_drift import make_drifted_batch, make_indistribution_batch


def test_in_distribution_no_flag():
    s = drift.compute_drift(
        make_indistribution_batch(), save_report=False, save_summary=False
    )
    assert s["dataset_drift"] is False
    assert s["drift_share"] < drift.DRIFT_SHARE_THRESHOLD


def test_simulated_drift_flag():
    s = drift.compute_drift(
        make_drifted_batch(), save_report=False, save_summary=False
    )
    assert s["dataset_drift"] is True
    assert s["drift_share"] >= drift.DRIFT_SHARE_THRESHOLD
    # prediction drift must also be detected (data + prediction drift)
    assert s["prediction_drift"]["drifted"] is True


def test_report_and_summary_written(tmp_path, monkeypatch):
    monkeypatch.setattr(drift, "REPORT_PATH", tmp_path / "drift_report.html")
    monkeypatch.setattr(drift, "SUMMARY_PATH", tmp_path / "drift_summary.json")
    drift.compute_drift(make_drifted_batch(), save_report=True, save_summary=True)
    html = (tmp_path / "drift_report.html").read_text(encoding="utf-8")
    assert len(html) > 1000 and "html" in html.lower()
    assert (tmp_path / "drift_summary.json").exists()
