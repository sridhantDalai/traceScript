"""End-to-end run on the real test video (testing/1.mp4), read-only.

Checks measured properties established in EXPERIMENT_REPORT.md. Marked slow
(~35 s on CPU).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT, TEST_VIDEO

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not TEST_VIDEO.is_file(), reason="testing/1.mp4 not present")]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    from app.services.analysis_service import AnalysisOptions, run_analysis

    before = TEST_VIDEO.stat().st_mtime, TEST_VIDEO.stat().st_size
    out = tmp_path_factory.mktemp("e2e")
    res = run_analysis(TEST_VIDEO, out, AnalysisOptions(visible_pen_end="upper"))
    assert (TEST_VIDEO.stat().st_mtime, TEST_VIDEO.stat().st_size) == before, "original video must not be modified"
    return res, out


def test_metadata(result):
    res, _ = result
    v = res["video"]
    assert (v["width"], v["height"]) == (848, 478)
    assert v["frames_decoded"] == 300
    assert v["fps_measured"] == pytest.approx(30.43, abs=0.05)


def test_tracking_coverage_and_accuracy(result):
    res, out = result
    a = res["tracking"]["assessment"]
    assert a["tracked_point"] == "pen_upper_end"
    assert a["usable_fraction"] > 0.95
    gt = json.loads((ROOT / "experiments" / "ground_truth_pen_top.json").read_text())["frames"]
    samples = json.loads((out / "trajectory.json").read_text())["samples"]
    errs = [np.hypot(samples[int(k)]["x_img"] - g[0], samples[int(k)]["y_img"] - g[1])
            for k, g in gt.items() if samples[int(k)]["x_img"] is not None]
    assert len(errs) >= 15
    assert np.median(errs) < 10.0 and np.max(errs) < 25.0


def test_camera_motion_detected(result):
    res, _ = result
    assert res["tracking"]["assessment"]["camera_shift_px_max_abs"] > 15  # measured ≈ 25 px vertical drift


def test_no_prediction_for_this_recording(result):
    res, _ = result
    rec = res["recognition"]
    assert rec["predicted_text"] is None
    assert rec["status"] in ("not_applicable", "not_available")
    assert "tip is not observed" in rec["reason"]


def test_artifacts_written(result):
    _, out = result
    for f in ("trajectory.csv", "trajectory.json", "analytics.json", "plots/reconstruction.png", "plots/time_series.png"):
        assert (out / f).is_file(), f
