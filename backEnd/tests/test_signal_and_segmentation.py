import numpy as np
import pytest

from app.core.feature_extraction import N_FEATURES, motion_analytics, trajectory_features
from app.core.signal_processing import OneEuroFilter, jitter_px, moving_average, one_euro, runs, savgol_kinematics
from app.core.stroke_segmentation import estimate_noise_floor_speed, segment


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1], bool)) == [(1, 3), (4, 5), (7, 10)]
    assert runs(np.array([], bool)) == []


def test_savgol_velocity_on_known_signal():
    t = np.arange(0, 3000, 1000 / 30)  # ms
    x = 50 * np.sin(2 * np.pi * 1.0 * t / 1000)  # 1 Hz, amplitude 50 px
    y = 2.0 * t / 1000 * 10  # constant 20 px/s
    k = savgol_kinematics(t, x, y, np.ones(len(t), bool), window_ms=230, polyorder=2)
    true_vx = 50 * 2 * np.pi * np.cos(2 * np.pi * t / 1000)
    inner = slice(10, -10)
    assert np.max(np.abs(k.vx[inner] - true_vx[inner])) < 0.08 * 50 * 2 * np.pi
    assert np.allclose(k.vy[inner], 20.0, atol=0.5)


def test_savgol_does_not_bridge_gaps():
    t = np.arange(60) * 33.3
    x = np.arange(60, dtype=float)
    valid = np.ones(60, bool)
    valid[20:30] = False
    x[20:30] = np.nan
    k = savgol_kinematics(t, x, x.copy(), valid)
    assert np.all(np.isnan(k.x[20:30]))
    assert np.all(np.isfinite(k.x[:20])) and np.all(np.isfinite(k.x[30:]))


def test_variable_frame_rate_input():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(25, 45, 120))
    x = 10 * t / 1000  # 10 px/s
    k = savgol_kinematics(t, x, x, np.ones(len(t), bool))
    assert np.allclose(k.vx[5:-5], 10.0, atol=0.3)


def test_filters_reduce_jitter():
    rng = np.random.default_rng(1)
    t = np.arange(300) * 33.3
    x = 30 * np.sin(t / 700) + rng.normal(0, 3, 300)
    y = 20 * np.cos(t / 900) + rng.normal(0, 3, 300)
    v = np.ones(300, bool)
    j0 = jitter_px(x, y)
    k = savgol_kinematics(t, x, y, v)
    assert jitter_px(k.x, k.y) < 0.5 * j0
    assert jitter_px(one_euro(t, x, v), one_euro(t, y, v)) < j0
    assert jitter_px(moving_average(x, v, 5), moving_average(y, v, 5)) < j0
    f = OneEuroFilter()
    assert f(0.0, 5.0) == 5.0


def test_segmentation_finds_pause_and_reports_unknown_pen_state():
    t = np.arange(0, 3000, 1000 / 30)
    x = np.where(t < 1000, t * 0.1, np.where(t < 1800, 100.0, 100 + (t - 1800) * 0.1))  # move, stop 0.8 s, move
    y = np.zeros_like(x)
    v = np.ones(len(t), bool)
    k = savgol_kinematics(t, x, y, v, window_ms=130)
    res = segment(t, k.speed, k.x, k.y, v, noise_floor=5.0, pause_min_ms=120)
    pauses = [s for s in res.segments if s.kind == "pause"]
    assert len(pauses) == 1
    assert 900 < pauses[0].start_ms < 1200 and 1600 < pauses[0].end_ms < 1900
    assert res.pen_state == "unknown"
    assert any(b.kind == "pause" for b in res.boundaries)


def test_segmentation_marks_tracking_gaps():
    t = np.arange(90) * 33.3
    x = np.arange(90) * 3.0
    v = np.ones(90, bool)
    v[40:50] = False
    k = savgol_kinematics(t, np.where(v, x, np.nan), np.zeros(90), v)
    res = segment(t, k.speed, k.x, k.y, v, noise_floor=1.0)
    gaps = [s for s in res.segments if s.kind == "tracking_gap"]
    assert len(gaps) == 1 and gaps[0].start_index == 40 and gaps[0].end_index == 49


def test_noise_floor_positive_for_noisy_static_point():
    rng = np.random.default_rng(0)
    t = np.arange(200) * 33.3
    x, y = rng.normal(0, 2, 200), rng.normal(0, 2, 200)
    assert estimate_noise_floor_speed(x, y, t, np.ones(200, bool)) > 10


def test_features_shape_and_invariance():
    t = np.linspace(0, 1, 100)
    x = np.cos(2 * np.pi * t) * 40 + 200
    y = np.sin(2 * np.pi * t) * 40 + 100
    f1 = trajectory_features(x, y, t)
    f2 = trajectory_features(x * 3 + 17, y * 3 - 5, t)  # translated + scaled
    assert f1.shape[1] == N_FEATURES
    assert f1.shape == f2.shape
    assert np.allclose(f1[:, :6], f2[:, :6], atol=1e-4)
    assert np.allclose(f1[:, 5], 0.5)  # pen unknown


def test_motion_analytics_direction_bins():
    t = np.arange(60) * 33.3
    x = np.arange(60) * 2.0  # moving right
    y = np.zeros(60)
    v = np.ones(60, bool)
    k = savgol_kinematics(t, x, y, v)
    res = segment(t, k.speed, k.x, k.y, v, noise_floor=1.0)
    a = motion_analytics(t, k.x, k.y, k.speed, k.direction_deg, k.curvature, v, res.segments, 5.0)
    east = next(b for b in a["direction_bins"] if b["label"] == "E")
    assert east["share_percent"] > 95
    assert a["path_length_px"] == pytest.approx(118, abs=2)
