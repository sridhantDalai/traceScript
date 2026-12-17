"""Plots and reconstruction canvases (matplotlib, headless).

The "reconstruction" is a drawing of the *tracked pen point's* motion in
camera-stabilised coordinates. It is NOT the written content: on a side view
the image plane is not the paper plane, and the tracked point may be the
pen's upper end, which moves differently from the tip.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from .signal_processing import runs  # noqa: E402

SEG_COLORS = {"movement": "#0075de", "pause": "#ffb110", "tracking_gap": "#f64932"}
DPI = 110


def _shade_segments(ax, segments, t0: float) -> None:
    for s in segments:
        if s.kind == "movement":
            continue
        ax.axvspan((s.start_ms - t0) / 1000, (s.end_ms - t0) / 1000, color=SEG_COLORS[s.kind], alpha=0.18, lw=0)


def plot_trajectory(path: Path, raw_x, raw_y, sm_x, sm_y, status, title: str) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    det = status == "detected"
    pred = status == "predicted"
    ax[0].plot(raw_x, raw_y, "-", color="#bbbbbb", lw=0.8, zorder=1)
    ax[0].scatter(raw_x[det], raw_y[det], s=8, c=np.flatnonzero(det), cmap="viridis", zorder=2, label="detected")
    ax[0].scatter(raw_x[pred], raw_y[pred], s=18, facecolors="none", edgecolors="#f64932", zorder=3, label="predicted (gap)")
    ax[0].set_title("Raw tracked point (stabilised px)")
    ax[1].plot(sm_x, sm_y, "-", color="#0075de", lw=1.6)
    ax[1].set_title("Savitzky–Golay smoothed")
    for a in ax:
        a.invert_yaxis(); a.set_aspect("equal", adjustable="datalim"); a.grid(alpha=0.3)
        a.set_xlabel("x (px)"); a.set_ylabel("y (px, down)")
    ax[0].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=DPI); plt.close(fig)
    return path


def plot_time_series(path: Path, t_ms, raw_x, raw_y, kin, conf, segments, cam_dx, cam_dy, title: str) -> Path:
    t0 = t_ms[0]
    ts = (t_ms - t0) / 1000
    fig, ax = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
    ax[0].plot(ts, raw_x, ".", ms=3, color="#999", label="raw"); ax[0].plot(ts, kin.x, color="#0075de", label="smoothed")
    ax[0].set_ylabel("x (px)"); ax[0].legend(fontsize=8)
    ax[1].plot(ts, raw_y, ".", ms=3, color="#999"); ax[1].plot(ts, kin.y, color="#0075de"); ax[1].set_ylabel("y (px)")
    ax[1].invert_yaxis()
    ax[2].plot(ts, kin.speed, color="#0075de"); ax[2].set_ylabel("speed (px/s)")
    ax[3].plot(ts, kin.accel, color="#7a4cc2"); ax[3].set_ylabel("|accel| (px/s²)")
    ax[4].plot(ts, conf, color="#2a9d5c"); ax[4].set_ylabel("confidence"); ax[4].set_ylim(-0.05, 1.05)
    ax[5].plot(ts, cam_dx, label="camera dx"); ax[5].plot(ts, cam_dy, label="camera dy")
    ax[5].set_ylabel("camera shift (px)"); ax[5].legend(fontsize=8); ax[5].set_xlabel("time (s)")
    for a in ax[:5]:
        _shade_segments(a, segments, t0)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(title + "\n(yellow = low-speed pause, red = tracking gap)")
    fig.tight_layout(); fig.savefig(path, dpi=DPI); plt.close(fig)
    return path


def plot_reconstruction(path: Path, x, y, valid, status, segments, boundaries, title: str) -> Path:
    """Time-coloured path; dashed where bridged by prediction; red markers at gaps."""
    fig, ax = plt.subplots(figsize=(9, 6.5))
    n = len(x)
    cmap = plt.get_cmap("viridis")
    for s, e in runs(valid):
        if e - s < 2:
            continue
        pts = np.column_stack([x[s:e], y[s:e]])
        segs = np.stack([pts[:-1], pts[1:]], 1)
        colors = cmap(np.linspace(s, e - 1, e - s - 1) / max(1, n - 1))
        styles = ["--" if status[i] == "predicted" or status[i + 1] == "predicted" else "-" for i in range(s, e - 1)]
        lc = LineCollection(segs, colors=colors, linewidths=2.2, linestyles=styles)
        ax.add_collection(lc)
    for sg in segments:
        if sg.kind == "pause" and sg.x is not None:
            ax.scatter([sg.x], [sg.y], s=120, facecolors="none", edgecolors="#ffb110", lw=2, zorder=4)
    for b in boundaries:
        if b.kind == "velocity_minimum" and valid[b.index]:
            ax.scatter([x[b.index]], [y[b.index]], s=16, c="#f64932", zorder=5)
        if b.kind == "tracking_gap" and b.index > 0 and valid[b.index - 1]:
            ax.scatter([x[b.index - 1]], [y[b.index - 1]], marker="x", s=60, c="#f64932", zorder=5)
    if valid.any():
        ax.set_xlim(np.nanmin(x[valid]) - 10, np.nanmax(x[valid]) + 10)
        ax.set_ylim(np.nanmax(y[valid]) + 10, np.nanmin(y[valid]) - 10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.04); cb.set_label("normalised time")
    ax.set_title(title + "\n(dots: candidate velocity-minimum boundaries; rings: pauses; dashed: predicted)", fontsize=10)
    ax.set_xlabel("x (stabilised px)"); ax.set_ylabel("y (stabilised px, down)")
    fig.tight_layout(); fig.savefig(path, dpi=DPI); plt.close(fig)
    return path


def plot_direction_rose(path: Path, bins: list[dict]) -> Path:
    fig = plt.figure(figsize=(4.5, 4.5))
    ax = fig.add_subplot(projection="polar")
    if bins:
        ang = np.radians([b["angle_center_deg"] for b in bins])
        ax.bar(ang, [b["share_percent"] for b in bins], width=np.radians(40), color="#0075de", alpha=0.8)
    ax.set_title("Movement direction share (%)\n(image plane, distance-weighted)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=DPI); plt.close(fig)
    return path


def overlay_track_on_frame(path: Path, frame: np.ndarray, xs, ys, status, scale_to_proc: float = 1.0,
                           title: str | None = None) -> Path:
    """Draw the raw image-space track (current-frame coordinates) on a frame."""
    img = frame.copy()
    pts = [(int(x), int(y)) for x, y, s in zip(xs, ys, status) if s != "lost" and np.isfinite(x)]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, (0, 200, 255), 1, cv2.LINE_AA)
    if pts:
        cv2.circle(img, pts[-1], 6, (0, 0, 255), 2)
    if title:
        cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(path), img)
    return path
