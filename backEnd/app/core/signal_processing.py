"""Trajectory signal processing: gap-aware smoothing, derivatives, filters.

All functions operate on *runs* of valid samples. Tracking gaps (status
``lost``) split the signal; nothing is interpolated across them.

Filters provided (compared in Experiment 5):
  * Savitzky–Golay (default): local polynomial fit — low lag, preserves peaks,
    gives analytic 1st/2nd derivatives (Savitzky & Golay 1964).
  * One-Euro filter: adaptive low-pass for streaming use (Casiez et al. 2012).
  * Moving average: baseline.
The constant-velocity Kalman/RTS smoother lives in :mod:`pen_tracker`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive-exclusive (start, end) index pairs of consecutive True values."""
    m = np.asarray(mask, bool).astype(np.int8)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m, [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _odd(n: int) -> int:
    return n if n % 2 else n + 1


@dataclass
class Kinematics:
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    ax: np.ndarray
    ay: np.ndarray

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.vx, self.vy)

    @property
    def accel(self) -> np.ndarray:
        return np.hypot(self.ax, self.ay)

    @property
    def tangential_accel(self) -> np.ndarray:
        s = self.speed
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(s > 1e-9, (self.vx * self.ax + self.vy * self.ay) / s, 0.0)

    @property
    def direction_deg(self) -> np.ndarray:
        """Heading in degrees, image convention mapped to math convention (y up)."""
        return np.degrees(np.arctan2(-self.vy, self.vx))

    @property
    def curvature(self) -> np.ndarray:
        """Signed curvature κ = (x'y'' − y'x'') / |v|³ (1/px)."""
        s3 = self.speed ** 3
        with np.errstate(invalid="ignore", divide="ignore"):
            k = (self.vx * self.ay - self.vy * self.ax) / s3
        return np.where(s3 > 1e-6, k, np.nan)


def savgol_kinematics(t_ms: np.ndarray, x: np.ndarray, y: np.ndarray, valid: np.ndarray,
                      window_ms: float = 230.0, polyorder: int = 2) -> Kinematics:
    """Gap-aware Savitzky–Golay smoothing + derivatives (px, px/s, px/s²).

    Each valid run is resampled onto a uniform grid (median frame interval) so
    that variable-frame-rate input is handled, filtered, then sampled back.
    """
    n = len(t_ms)
    out = {k: np.full(n, np.nan) for k in ("x", "y", "vx", "vy", "ax", "ay")}
    for s, e in runs(valid):
        tt = t_ms[s:e] / 1000.0
        xx, yy = x[s:e], y[s:e]
        L = e - s
        if L == 1:
            out["x"][s], out["y"][s] = xx[0], yy[0]
            for k in ("vx", "vy", "ax", "ay"):
                out[k][s] = 0.0
            continue
        dt = float(np.median(np.diff(tt)))
        grid = np.arange(tt[0], tt[-1] + dt * 0.5, dt)
        gx, gy = np.interp(grid, tt, xx), np.interp(grid, tt, yy)
        win = _odd(max(3, int(round(window_ms / 1000.0 / dt))))
        if win > len(grid):
            win = _odd(len(grid)) if len(grid) % 2 else len(grid) - 1
        po = min(polyorder, win - 1)
        if win < 3 or po < 1:
            vx = np.gradient(gx, dt); vy = np.gradient(gy, dt)
            res = (gx, gy, vx, vy, np.gradient(vx, dt), np.gradient(vy, dt))
        else:
            po2 = min(max(po, 2), win - 1)  # 2nd derivative needs polyorder ≥ 2
            res = (
                savgol_filter(gx, win, po, mode="interp"),
                savgol_filter(gy, win, po, mode="interp"),
                savgol_filter(gx, win, po, deriv=1, delta=dt, mode="interp"),
                savgol_filter(gy, win, po, deriv=1, delta=dt, mode="interp"),
                savgol_filter(gx, win, po2, deriv=2, delta=dt, mode="interp"),
                savgol_filter(gy, win, po2, deriv=2, delta=dt, mode="interp"),
            )
        for key, arr in zip(("x", "y", "vx", "vy", "ax", "ay"), res):
            out[key][s:e] = np.interp(tt, grid, arr)
    return Kinematics(**out)


def moving_average(x: np.ndarray, valid: np.ndarray, k: int = 5) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for s, e in runs(valid):
        seg = x[s:e]
        kk = min(k, len(seg))
        pad = kk // 2
        padded = np.pad(seg, (pad, kk - 1 - pad), mode="edge")
        out[s:e] = np.convolve(padded, np.ones(kk) / kk, mode="valid")
    return out


class OneEuroFilter:
    """One-Euro filter (Casiez, Roussel & Vogel, CHI 2012) for streaming smoothing."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x = None
        self._dx = 0.0
        self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x, self._dx, self._t = None, 0.0, None

    def __call__(self, t_s: float, x: float) -> float:
        if self._x is None:
            self._x, self._t = x, t_s
            return x
        dt = max(1e-6, t_s - self._t)
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t_s
        return self._x


def one_euro(t_ms: np.ndarray, x: np.ndarray, valid: np.ndarray, **kw) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for s, e in runs(valid):
        f = OneEuroFilter(**kw)
        for i in range(s, e):
            out[i] = f(t_ms[i] / 1000.0, x[i])
    return out


def jitter_px(x: np.ndarray, y: np.ndarray) -> float:
    """Robust high-frequency jitter: median |second difference| magnitude."""
    m = ~np.isnan(x) & ~np.isnan(y)
    if m.sum() < 3:
        return float("nan")
    d2x = np.diff(x[m], 2)
    d2y = np.diff(y[m], 2)
    return float(np.median(np.hypot(d2x, d2y)))
