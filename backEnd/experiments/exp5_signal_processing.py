"""Experiment 5 — compare trajectory smoothing filters on the real test-video track.

Input : experiments/output/pipeline_test_video/trajectory.json (from exp4_7)
Ground truth: experiments/ground_truth_pen_top.json (image coordinates)
Metrics per filter:
  * GT error (px) at the 16 annotated frames (filtered stabilised coords + camera shift → image coords)
  * jitter = median |second difference| (px) — residual high-frequency noise
  * lag = lag (in frames) maximising cross-correlation of filtered vs raw velocity
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.pen_tracker import PenTracker  # noqa: E402
from app.core.signal_processing import jitter_px, moving_average, one_euro, savgol_kinematics  # noqa: E402

OUT = ROOT / "experiments" / "output" / "exp5"
TRAJ = ROOT / "experiments" / "output" / "pipeline_test_video" / "trajectory.json"
GT = {int(k): np.array(v, float) for k, v in json.loads((ROOT / "experiments" / "ground_truth_pen_top.json").read_text())["frames"].items()}


def lag_frames(raw: np.ndarray, filt: np.ndarray, max_lag: int = 6) -> int:
    a = np.diff(raw); b = np.diff(filt)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    best, bl = -np.inf, 0
    for L in range(-max_lag, max_lag + 1):
        c = np.sum(a[max(0, -L):len(a) - max(0, L)] * b[max(0, L):len(b) - max(0, -L)])
        if c > best:
            best, bl = c, L
    return bl


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads(TRAJ.read_text())["samples"]
    t = np.array([s["timestamp_ms"] for s in d])
    x = np.array([np.nan if s["x"] is None else s["x"] for s in d])
    y = np.array([np.nan if s["y"] is None else s["y"] for s in d])
    cdx = np.array([s["camera_dx"] for s in d]); cdy = np.array([s["camera_dy"] for s in d])
    valid = np.isfinite(x)

    filters = {"raw": (x, y), "moving_average_5": (moving_average(x, valid, 5), moving_average(y, valid, 5))}
    filters["one_euro(min_cutoff=1.5,beta=0.02)"] = (one_euro(t, x, valid), one_euro(t, y, valid))
    filters["one_euro(min_cutoff=3,beta=0.05)"] = (one_euro(t, x, valid, min_cutoff=3.0, beta=0.05), one_euro(t, y, valid, min_cutoff=3.0, beta=0.05))
    for w in (130, 230, 330):
        k = savgol_kinematics(t, x, y, valid, window_ms=w, polyorder=2)
        filters[f"savgol({w}ms,p2)"] = (k.x, k.y)
    pt = PenTracker(frame_diag_px=float(np.hypot(848, 478)))
    est, _ = pt._smooth(t, np.column_stack([x, y]), np.ones(len(t)))
    filters["kalman_cv_rts"] = (est[:, 0], est[:, 1])

    rows = []
    for name, (fx, fy) in filters.items():
        errs = [float(np.hypot(fx[k] + cdx[k] - g[0], fy[k] + cdy[k] - g[1])) for k, g in GT.items()]
        rows.append({"filter": name, "gt_median_err_px": round(float(np.median(errs)), 2),
                     "gt_mean_err_px": round(float(np.mean(errs)), 2), "gt_max_err_px": round(float(np.max(errs)), 2),
                     "jitter_px": round(jitter_px(fx, fy), 3),
                     "lag_frames_x": lag_frames(x, fx), "lag_frames_y": lag_frames(y, fy)})
    (OUT / "filter_comparison.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['filter']:<36} GT median {r['gt_median_err_px']:>6} mean {r['gt_mean_err_px']:>6} max {r['gt_max_err_px']:>6} "
              f"jitter {r['jitter_px']:>6}  lag x/y {r['lag_frames_x']}/{r['lag_frames_y']}")

    sl = slice(60, 150)
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for name in ("raw", "one_euro(min_cutoff=1.5,beta=0.02)", "savgol(230ms,p2)", "kalman_cv_rts"):
        fx, fy = filters[name]
        st = dict(ls="", marker=".", color="#999") if name == "raw" else dict(lw=1.5)
        ax[0].plot(t[sl] / 1000, fx[sl], label=name, **st); ax[1].plot(t[sl] / 1000, fy[sl], **st)
    for k, g in GT.items():
        if sl.start <= k < sl.stop:
            ax[0].plot(t[k] / 1000, g[0] - cdx[k], "g+", ms=12, mew=2); ax[1].plot(t[k] / 1000, g[1] - cdy[k], "g+", ms=12, mew=2)
    ax[0].set_ylabel("x stabilised (px)"); ax[1].set_ylabel("y stabilised (px)"); ax[1].set_xlabel("time (s)")
    ax[0].legend(fontsize=8); ax[1].invert_yaxis()
    fig.suptitle("Experiment 5 — filter comparison (frames 60–150; green + = manual annotation)")
    fig.tight_layout(); fig.savefig(OUT / "filter_comparison.png", dpi=110)


if __name__ == "__main__":
    main()
