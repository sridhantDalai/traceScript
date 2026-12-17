"""Feature extraction for (a) the sequence recogniser and (b) motion analytics.

Model features follow common online-handwriting practice (e.g. Graves et al.
2009; Carbune et al. 2020): the trajectory is normalised for position and
scale, resampled at equal *arc-length* steps (removing writing-speed
variation), and described per point by pen displacement, direction (cos/sin),
turning angle, a pen-state channel and log-speed. The exact same function is
used for training data and for video-derived trajectories so representations
cannot silently diverge.
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = ["dx", "dy", "cos_dir", "sin_dir", "turn", "pen", "log_speed"]
N_FEATURES = len(FEATURE_NAMES)


def normalise(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Centre and scale so the robust vertical extent is 1 (y up)."""
    y = -np.asarray(y, float)  # image y is down; features use y up
    x = np.asarray(x, float)
    h = np.percentile(y, 95) - np.percentile(y, 5)
    w = np.percentile(x, 95) - np.percentile(x, 5)
    scale = h if h > 1e-6 else (w if w > 1e-6 else 1.0)
    return (x - np.median(x)) / scale, (y - np.median(y)) / scale, float(scale)


def resample_arclength(x: np.ndarray, y: np.ndarray, t: np.ndarray, pen: np.ndarray, step: float):
    """Resample a polyline to equal arc-length steps. Pen-state changes and
    time are interpolated along the path (nearest for pen)."""
    d = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] < step:
        return x[:1], y[:1], t[:1], pen[:1]
    grid = np.arange(0.0, s[-1] + 1e-9, step)
    xi = np.interp(grid, s, x)
    yi = np.interp(grid, s, y)
    ti = np.interp(grid, s, t)
    idx = np.clip(np.searchsorted(s, grid), 0, len(pen) - 1)
    return xi, yi, ti, pen[idx]


def trajectory_features(x: np.ndarray, y: np.ndarray, t_s: np.ndarray, pen: np.ndarray | None = None,
                        step: float = 0.05) -> np.ndarray:
    """(N, 7) feature matrix. ``pen``: 1 = down, 0 = up, 0.5 = unknown."""
    x, y, t_s = np.asarray(x, float), np.asarray(y, float), np.asarray(t_s, float)
    if pen is None:
        pen = np.full(len(x), 0.5)
    xn, yn, _ = normalise(x, y)
    xr, yr, tr, pr = resample_arclength(xn, yn, t_s, np.asarray(pen, float), step)
    if len(xr) < 2:
        return np.zeros((1, N_FEATURES), np.float32)
    dx = np.diff(xr, prepend=xr[0])
    dy = np.diff(yr, prepend=yr[0])
    ang = np.arctan2(dy, dx)
    turn = np.diff(ang, prepend=ang[0])
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    dt = np.maximum(np.diff(tr, prepend=tr[0]), 1e-3)
    speed = np.hypot(dx, dy) / dt
    feats = np.column_stack([dx / step, dy / step, np.cos(ang), np.sin(ang), turn / np.pi, pr,
                             np.log1p(speed) - 1.0])
    return feats.astype(np.float32)


# --------------------------------------------------------------- analytics
DIRECTION_LABELS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def motion_analytics(t_ms: np.ndarray, x: np.ndarray, y: np.ndarray, speed: np.ndarray, direction_deg: np.ndarray,
                     curvature: np.ndarray, valid: np.ndarray, segments: list, moving_threshold: float,
                     turn_threshold_deg: float = 45.0) -> dict:
    """Summary statistics of the (stabilised, smoothed) trajectory."""
    v = valid & np.isfinite(speed)
    total_ms = float(t_ms[-1] - t_ms[0]) if len(t_ms) > 1 else 0.0
    dt = np.diff(t_ms, append=t_ms[-1] + (np.median(np.diff(t_ms)) if len(t_ms) > 1 else 33.3))
    moving = v & (speed > moving_threshold)
    path = float(np.nansum(np.where(v[1:] & v[:-1], np.hypot(np.diff(x), np.diff(y)), 0.0)))

    # direction histogram over moving samples, weighted by distance travelled
    bins = []
    if moving.any():
        ang = (direction_deg[moving] + 360.0 + 22.5) % 360.0
        k = (ang // 45).astype(int) % 8
        w = speed[moving] * dt[moving] / 1000.0
        counts = np.bincount(k, weights=w, minlength=8)
        share = counts / max(counts.sum(), 1e-9) * 100
        bins = [{"label": DIRECTION_LABELS[i], "angle_center_deg": i * 45, "sample_count": int((k == i).sum()),
                 "share_percent": round(float(share[i]), 1)} for i in range(8)]

    # direction changes: heading change ≥ threshold between consecutive moving samples (smoothed)
    changes = 0
    turn_idx: list[int] = []
    if moving.sum() > 2:
        idx = np.flatnonzero(moving)
        hd = direction_deg[idx]
        dturn = np.abs((np.diff(hd) + 180) % 360 - 180)
        contiguous = np.diff(idx) == 1
        hits = np.flatnonzero((dturn >= turn_threshold_deg) & contiguous)
        # count clusters of consecutive hits once
        if hits.size:
            groups = np.split(hits, np.flatnonzero(np.diff(hits) > 2) + 1)
            changes = len(groups)
            turn_idx = [int(idx[g[len(g) // 2] + 1]) for g in groups]

    pauses = [s for s in segments if s.kind == "pause"]
    moves = [s for s in segments if s.kind == "movement"]
    gaps = [s for s in segments if s.kind == "tracking_gap"]
    finite_speed = speed[v]
    return {
        "total_duration_ms": round(total_ms, 1),
        "tracked_duration_ms": round(float(dt[v].sum()), 1),
        "moving_duration_ms": round(float(sum(s.duration_ms for s in moves)), 1),
        "pause_duration_ms": round(float(sum(s.duration_ms for s in pauses)), 1),
        "gap_duration_ms": round(float(sum(s.duration_ms for s in gaps)), 1),
        "path_length_px": round(path, 1),
        "mean_speed_px_s": round(float(np.mean(finite_speed)), 1) if finite_speed.size else 0.0,
        "median_speed_px_s": round(float(np.median(finite_speed)), 1) if finite_speed.size else 0.0,
        "peak_speed_px_s": round(float(np.percentile(finite_speed, 99)), 1) if finite_speed.size else 0.0,
        "movement_segment_count": len(moves),
        "pause_count": len(pauses),
        "tracking_gap_count": len(gaps),
        "direction_change_count": changes,
        "direction_change_indices": turn_idx,
        "direction_change_threshold_deg": turn_threshold_deg,
        "median_abs_curvature_per_px": round(float(np.nanmedian(np.abs(curvature[moving]))), 5) if moving.any() else None,
        "extent_px": {
            "x_min": round(float(np.nanmin(x[v])), 1) if v.any() else None,
            "x_max": round(float(np.nanmax(x[v])), 1) if v.any() else None,
            "y_min": round(float(np.nanmin(y[v])), 1) if v.any() else None,
            "y_max": round(float(np.nanmax(y[v])), 1) if v.any() else None,
        },
        "direction_bins": bins,
    }
