"""Movement / pause segmentation and *candidate* stroke boundaries.

Ground rules (from the project brief, and from the test video):
  * A pause is NOT assumed to be a character or word boundary.
  * Movement is NOT assumed to be pen-on-paper contact. Without a view of the
    tip/paper (or a contact sensor) pen-up vs pen-down is unobservable, so
    ``pen_state`` is always reported as ``"unknown"`` here.

Methods
  1. Speed hysteresis: samples are ``moving`` above ``hi`` and ``paused`` below
     ``lo``; ``lo`` is bounded below by a measured noise floor so tracking
     jitter is not reported as motion.
  2. Velocity minima: in online handwriting, strokes are commonly segmented at
     local speed minima (Plamondon's kinematic theory; delta-lognormal
     models). Minima whose speed is < ``min_ratio`` × the neighbouring peaks
     are reported as *candidate* boundaries.
  3. Tracking gaps are boundaries of type ``tracking_gap`` (evidence missing).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks

from .signal_processing import runs


@dataclass
class Segment:
    id: int
    kind: str  # "movement" | "pause" | "tracking_gap"
    start_index: int
    end_index: int  # inclusive
    start_ms: float
    end_ms: float
    duration_ms: float
    path_length_px: float = 0.0
    mean_speed: float = 0.0
    x: float | None = None  # mean stabilised position (useful for plotting pause nodes)
    y: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Boundary:
    index: int
    time_ms: float
    kind: str  # "pause" | "velocity_minimum" | "tracking_gap"
    strength: float  # 0..1, how pronounced the evidence is
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SegmentationResult:
    segments: list[Segment]
    boundaries: list[Boundary]
    speed_lo: float
    speed_hi: float
    noise_floor_speed: float
    pen_state: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "segments": [s.to_dict() for s in self.segments],
            "candidate_boundaries": [b.to_dict() for b in self.boundaries],
            "speed_threshold_low": self.speed_lo,
            "speed_threshold_high": self.speed_hi,
            "noise_floor_speed": self.noise_floor_speed,
            "pen_state": self.pen_state,
        }


def estimate_noise_floor_speed(raw_x: np.ndarray, raw_y: np.ndarray, t_ms: np.ndarray, valid: np.ndarray) -> float:
    """Speed attributable to measurement jitter alone.

    Uses the high-frequency residual (raw − 5-sample median) whose spread is
    dominated by detection noise, converted to the speed scale of the
    smoothing window. Conservative: it is better to under-report pauses than
    to call jitter a movement.
    """
    from scipy.ndimage import median_filter

    res = []
    for s, e in runs(valid):
        if e - s < 7:
            continue
        rx = raw_x[s:e] - median_filter(raw_x[s:e], 5, mode="nearest")
        ry = raw_y[s:e] - median_filter(raw_y[s:e], 5, mode="nearest")
        res.append(np.hypot(rx, ry))
    if not res:
        return 0.0
    sigma = 1.4826 * float(np.median(np.concatenate(res)))  # robust σ of position noise (px)
    dt = float(np.median(np.diff(t_ms))) / 1000.0 if len(t_ms) > 1 else 1 / 30
    # after Savitzky–Golay smoothing over ~7 samples the residual velocity noise is ≈ σ / (dt·√(N·(N²−1)/12))
    n = 7
    return float(sigma / (dt * np.sqrt(n * (n * n - 1) / 12.0)) * 3.0)  # 3σ


def segment(t_ms: np.ndarray, speed: np.ndarray, x: np.ndarray, y: np.ndarray, valid: np.ndarray,
            noise_floor: float, pause_min_ms: float = 120.0, min_ratio: float = 0.5) -> SegmentationResult:
    n = len(t_ms)
    sp = np.where(valid, speed, np.nan)
    finite = sp[np.isfinite(sp)]
    if finite.size == 0:
        segs = [Segment(0, "tracking_gap", 0, n - 1, float(t_ms[0]), float(t_ms[-1]), float(t_ms[-1] - t_ms[0]))] if n else []
        return SegmentationResult(segs, [], 0.0, 0.0, noise_floor)
    p90 = float(np.percentile(finite, 90))
    lo = max(noise_floor, 0.10 * p90)
    hi = max(1.5 * lo, 0.20 * p90)

    # hysteresis state per sample
    state = np.empty(n, dtype=object)
    cur = "pause"
    for i in range(n):
        if not valid[i] or not np.isfinite(sp[i]):
            state[i] = "tracking_gap"
            continue
        if cur == "pause" and sp[i] > hi:
            cur = "movement"
        elif cur == "movement" and sp[i] < lo:
            cur = "pause"
        state[i] = cur

    # merge pauses shorter than pause_min_ms into movement
    def blocks(st):
        out, s = [], 0
        for i in range(1, n + 1):
            if i == n or st[i] != st[s]:
                out.append((st[s], s, i - 1))
                s = i
        return out

    for kind, s, e in blocks(state):
        if kind == "pause" and (t_ms[e] - t_ms[s]) < pause_min_ms:
            state[s:e + 1] = "movement"

    segs: list[Segment] = []
    for sid, (kind, s, e) in enumerate(blocks(state)):
        dur = float(t_ms[e] - t_ms[s]) + (float(np.median(np.diff(t_ms))) if n > 1 else 0.0)
        seg = Segment(sid, kind, int(s), int(e), float(t_ms[s]), float(t_ms[e]), dur)
        if kind != "tracking_gap":
            xs, ys = x[s:e + 1], y[s:e + 1]
            seg.path_length_px = float(np.nansum(np.hypot(np.diff(xs), np.diff(ys)))) if e > s else 0.0
            seg.mean_speed = float(np.nanmean(sp[s:e + 1]))
            seg.x, seg.y = float(np.nanmean(xs)), float(np.nanmean(ys))
        segs.append(seg)

    bounds: list[Boundary] = []
    for sg in segs:
        if sg.kind == "pause":
            bounds.append(Boundary(sg.start_index, sg.start_ms, "pause", float(min(1.0, sg.duration_ms / 500.0)),
                                   f"speed below {lo:.1f} px/s for {sg.duration_ms:.0f} ms"))
        elif sg.kind == "tracking_gap":
            bounds.append(Boundary(sg.start_index, sg.start_ms, "tracking_gap", 1.0, "no pen estimate — evidence missing"))
    # velocity minima inside movement segments
    for sg in segs:
        if sg.kind != "movement" or sg.end_index - sg.start_index < 4:
            continue
        seg_sp = sp[sg.start_index:sg.end_index + 1]
        mins, _ = find_peaks(-seg_sp, distance=3)
        peaks, _ = find_peaks(seg_sp, distance=2)
        for m in mins:
            left = seg_sp[peaks[peaks < m]].max() if np.any(peaks < m) else np.nan
            right = seg_sp[peaks[peaks > m]].max() if np.any(peaks > m) else np.nan
            ref = np.nanmin([left, right])
            if not np.isfinite(ref) or ref <= 0:
                continue
            ratio = seg_sp[m] / ref
            if ratio < min_ratio:
                i = sg.start_index + int(m)
                bounds.append(Boundary(i, float(t_ms[i]), "velocity_minimum", float(1.0 - ratio),
                                       f"speed {seg_sp[m]:.0f} px/s vs neighbouring peak {ref:.0f} px/s"))
    bounds.sort(key=lambda b: b.index)
    return SegmentationResult(segs, bounds, float(lo), float(hi), float(noise_floor))
