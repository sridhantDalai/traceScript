"""Temporal pen tracking: tracklet linking, track selection, Kalman/RTS gap handling.

Pipeline (offline — the whole video is available, so we can look both ways):

1.  Candidates (from :mod:`pen_detector`) are expressed in *camera-stabilised*
    coordinates (image position minus estimated camera shift).
2.  Greedy gated association links candidates into tracklets.
3.  Tracklets are scored by detection quality × length × *motion*. Static
    scene structure (door edges, table edges) has ~zero stabilised motion and
    is suppressed; a held pen moves.
4.  Non-overlapping, spatially consistent tracklets are chained into the pen track.
5.  A constant-velocity Kalman filter + Rauch–Tung–Striebel smoother runs over
    the selected observations: innovation outliers are rejected, gaps up to
    ``max_gap`` frames are bridged (status ``predicted``), longer gaps are
    reported as ``lost`` with no coordinates. Nothing is silently invented.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pen_detector import PenCandidate

STATUS_DETECTED = "detected"
STATUS_PREDICTED = "predicted"  # short gap bridged by the motion model
STATUS_LOST = "lost"  # no estimate (gap too long / never acquired)


@dataclass
class FrameObservation:
    index: int
    timestamp_ms: float
    cam_dx: float
    cam_dy: float
    cam_reliable: bool
    candidates: list[PenCandidate]
    hand_detected: bool


@dataclass
class TrackedPoint:
    frame_index: int
    timestamp_ms: float
    status: str
    x: float | None  # image coords (processing resolution)
    y: float | None
    x_stab: float | None  # camera-stabilised coords
    y_stab: float | None
    confidence: float
    orientation_deg: float | None = None
    axis_exit_x: float | None = None
    axis_exit_y: float | None = None
    visible_length_px: float | None = None
    cam_dx: float = 0.0
    cam_dy: float = 0.0
    n_candidates: int = 0
    outlier_rejected: bool = False


@dataclass
class _Tracklet:
    tid: int
    frames: list[int] = field(default_factory=list)  # positions in the observation list
    cand: list[PenCandidate] = field(default_factory=list)
    pos: list[np.ndarray] = field(default_factory=list)  # stabilised free end

    @property
    def start(self) -> int:
        return self.frames[0]

    @property
    def end(self) -> int:
        return self.frames[-1]

    def predict(self, k: int) -> np.ndarray:
        if len(self.pos) >= 3:
            v = (self.pos[-1] - self.pos[-3]) / max(1, self.frames[-1] - self.frames[-3])
            return self.pos[-1] + v * (k - self.frames[-1])
        return self.pos[-1]

    def score(self) -> float:
        p = np.array(self.pos)
        motion = float(np.sqrt(p.var(0).sum())) if len(p) > 1 else 0.0
        motion_factor = float(np.clip(motion / 4.0, 0.1, 1.0))  # <~4 px rms ⇒ static structure
        return float(sum(c.score for c in self.cand)) * motion_factor


@dataclass
class TrackingResult:
    points: list[TrackedPoint]
    n_tracklets: int
    selected_tracklets: list[dict]
    rejected_outliers: int

    @property
    def coverage(self) -> float:
        if not self.points:
            return 0.0
        return float(np.mean([p.status == STATUS_DETECTED for p in self.points]))


class PenTracker:
    def __init__(self, frame_diag_px: float, max_gap_frames: int = 5, gate_frac: float = 0.12,
                 meas_sigma_px: float = 4.0, accel_sigma_px_s2: float = 4000.0, min_tracklet_frames: int = 3):
        self.max_gap = max_gap_frames
        self.gate_px = gate_frac * frame_diag_px
        self.meas_sigma = meas_sigma_px
        self.accel_sigma = accel_sigma_px_s2
        self.min_tracklet_frames = min_tracklet_frames

    # ---------------------------------------------------------------- linking
    def _link(self, obs: list[FrameObservation]) -> list[_Tracklet]:
        active: list[_Tracklet] = []
        done: list[_Tracklet] = []
        nid = 0
        for k, o in enumerate(obs):
            # retire tracklets that have been missing too long
            still = []
            for t in active:
                (still if k - t.end <= self.max_gap + 1 else done).append(t)
            active = still
            stab = [np.array([c.free_end[0] - o.cam_dx, c.free_end[1] - o.cam_dy]) for c in o.candidates]
            pairs = []
            for ti, t in enumerate(active):
                pred = t.predict(k)
                gap = k - t.end
                gate = self.gate_px * (1.0 + 0.3 * (gap - 1))
                for ci, s in enumerate(stab):
                    d = float(np.linalg.norm(s - pred))
                    dang = abs((o.candidates[ci].orientation_deg - t.cand[-1].orientation_deg + 180) % 360 - 180)
                    if d <= gate and dang <= 40:
                        pairs.append((d, ti, ci))
            used_t, used_c = set(), set()
            for d, ti, ci in sorted(pairs):
                if ti in used_t or ci in used_c:
                    continue
                used_t.add(ti); used_c.add(ci)
                t = active[ti]
                t.frames.append(k); t.cand.append(o.candidates[ci]); t.pos.append(stab[ci])
            for ci, c in enumerate(o.candidates):
                if ci not in used_c and c.score >= 0.35:
                    active.append(_Tracklet(nid, [k], [c], [stab[ci]]))
                    nid += 1
        done.extend(active)
        return [t for t in done if len(t.frames) >= self.min_tracklet_frames]

    def _select(self, tracklets: list[_Tracklet], diag: float) -> list[_Tracklet]:
        if not tracklets:
            return []
        ranked = sorted(tracklets, key=lambda t: t.score(), reverse=True)
        best = ranked[0]
        sel = [best]
        per_frame_best = best.score() / len(best.frames)
        for t in ranked[1:]:
            if t.score() / len(t.frames) < 0.35 * per_frame_best:
                continue
            if any(not (t.end < s.start or t.start > s.end) for s in sel):
                continue  # overlaps in time with the chosen track
            before = max((s for s in sel if s.end < t.start), key=lambda s: s.end, default=None)
            after = min((s for s in sel if s.start > t.end), key=lambda s: s.start, default=None)
            ok = True
            for nb, a, b in ((before, t.pos[0], None), (after, t.pos[-1], None)):
                if nb is None:
                    continue
                ref = nb.pos[-1] if nb is before else nb.pos[0]
                if np.linalg.norm(a - ref) > 0.25 * diag:
                    ok = False
            if ok:
                sel.append(t)
        return sorted(sel, key=lambda t: t.start)

    def _extend(self, sel: list[_Tracklet], obs: list[FrameObservation]) -> None:
        """Grow selected tracklets backward/forward into frames not covered by any
        selected tracklet, using gated nearest candidates (tracklet starts are
        often a frame or two late because the linker needs a few frames to commit)."""
        covered = {k for t in sel for k in t.frames}
        for t in sel:
            for direction in (-1, 1):
                k = t.start - 1 if direction < 0 else t.end + 1
                misses = 0
                while 0 <= k < len(obs) and k not in covered and misses <= self.max_gap:
                    o = obs[k]
                    ref = t.pos[0] if direction < 0 else t.pos[-1]
                    ref_c = t.cand[0] if direction < 0 else t.cand[-1]
                    best, bd = None, self.gate_px * 0.5
                    for c in o.candidates:
                        s = np.array([c.free_end[0] - o.cam_dx, c.free_end[1] - o.cam_dy])
                        d = float(np.linalg.norm(s - ref))
                        dang = abs((c.orientation_deg - ref_c.orientation_deg + 180) % 360 - 180)
                        if d < bd and dang <= 40:
                            best, bd = (c, s), d
                    if best is None:
                        misses += 1
                    else:
                        misses = 0
                        if direction < 0:
                            t.frames.insert(0, k); t.cand.insert(0, best[0]); t.pos.insert(0, best[1])
                        else:
                            t.frames.append(k); t.cand.append(best[0]); t.pos.append(best[1])
                        covered.add(k)
                    k += direction

    # ----------------------------------------------------------- Kalman / RTS
    def _smooth(self, ts: np.ndarray, meas: np.ndarray, r_scale: np.ndarray):
        """CV Kalman filter + RTS smoother. meas: (N,2) with NaN for missing."""
        n = len(ts)
        F = lambda dt: np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

        def Q(dt):
            q = self.accel_sigma ** 2
            return q * np.array([[dt**4 / 4, 0, dt**3 / 2, 0], [0, dt**4 / 4, 0, dt**3 / 2],
                                 [dt**3 / 2, 0, dt**2, 0], [0, dt**3 / 2, 0, dt**2]])

        first = int(np.flatnonzero(~np.isnan(meas[:, 0]))[0])
        x = np.array([meas[first, 0], meas[first, 1], 0.0, 0.0])
        P = np.diag([self.meas_sigma**2] * 2 + [300.0**2] * 2)
        xs_f, Ps_f, xs_p, Ps_p, Fs = [], [], [], [], []
        outlier = np.zeros(n, bool)
        for k in range(n):
            dt = (ts[k] - ts[k - 1]) / 1000.0 if k > 0 else 0.0
            Fk = F(dt)
            if k > 0:
                x = Fk @ x
                P = Fk @ P @ Fk.T + Q(dt)
            xs_p.append(x.copy()); Ps_p.append(P.copy()); Fs.append(Fk)
            if k >= first and not np.isnan(meas[k, 0]):
                R = np.eye(2) * (self.meas_sigma * r_scale[k]) ** 2
                y = meas[k] - H @ x
                S = H @ P @ H.T + R
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 > 13.8 and k > first + 2:  # χ²(2) 99.9 % — reject outlier
                    outlier[k] = True
                else:
                    K = P @ H.T @ np.linalg.inv(S)
                    x = x + K @ y
                    P = (np.eye(4) - K @ H) @ P
            xs_f.append(x.copy()); Ps_f.append(P.copy())
        xs = [None] * n
        xs[-1] = xs_f[-1]
        for k in range(n - 2, -1, -1):
            C = Ps_f[k] @ Fs[k + 1].T @ np.linalg.inv(Ps_p[k + 1])
            xs[k] = xs_f[k] + C @ (xs[k + 1] - xs_p[k + 1])
        return np.array(xs), outlier

    # -------------------------------------------------------------------- run
    def run(self, obs: list[FrameObservation], frame_w: int, frame_h: int) -> TrackingResult:
        diag = float(np.hypot(frame_w, frame_h))
        tracklets = self._link(obs)
        sel = self._select(tracklets, diag)
        self._extend(sel, obs)
        n = len(obs)
        chosen: list[PenCandidate | None] = [None] * n
        for t in sel:
            for k, c in zip(t.frames, t.cand):
                chosen[k] = c
        ts = np.array([o.timestamp_ms for o in obs], float)
        meas = np.full((n, 2), np.nan)
        rsc = np.ones(n)
        for k, c in enumerate(chosen):
            if c is not None:
                o = obs[k]
                meas[k] = (c.free_end[0] - o.cam_dx, c.free_end[1] - o.cam_dy)
                rsc[k] = 1.0 / max(0.2, c.score) * (1.0 if o.cam_reliable else 1.5)

        points: list[TrackedPoint] = []
        n_out = 0
        if np.isnan(meas[:, 0]).all():
            for o in obs:
                points.append(TrackedPoint(o.index, o.timestamp_ms, STATUS_LOST, None, None, None, None, 0.0,
                                           cam_dx=o.cam_dx, cam_dy=o.cam_dy, n_candidates=len(o.candidates)))
            return TrackingResult(points, len(tracklets), [], 0)

        est, outlier = self._smooth(ts, meas, rsc)
        n_out = int(outlier.sum())
        have = ~np.isnan(meas[:, 0]) & ~outlier
        idx_have = np.flatnonzero(have)
        # distance (in frames) to nearest real observation on each side → gap length
        for k, o in enumerate(obs):
            c = chosen[k]
            if have[k]:
                st = STATUS_DETECTED
                xs_, ys_ = meas[k]
                conf = float(np.clip(c.score, 0, 1)) * (1.0 if o.cam_reliable else 0.7)
            else:
                prev = idx_have[idx_have < k]
                nxt = idx_have[idx_have > k]
                inside = len(prev) and len(nxt)
                gap = (nxt[0] - prev[-1] - 1) if inside else None
                if inside and gap <= self.max_gap:
                    st = STATUS_PREDICTED
                    xs_, ys_ = est[k, 0], est[k, 1]
                    dist = min(k - prev[-1], nxt[0] - k)
                    conf = 0.5 * (0.8 ** dist)
                else:
                    st, xs_, ys_, conf = STATUS_LOST, None, None, 0.0
            src = c if (c is not None and have[k]) else None
            points.append(TrackedPoint(
                frame_index=o.index, timestamp_ms=o.timestamp_ms, status=st,
                x=None if xs_ is None else float(xs_ + o.cam_dx), y=None if ys_ is None else float(ys_ + o.cam_dy),
                x_stab=None if xs_ is None else float(xs_), y_stab=None if ys_ is None else float(ys_),
                confidence=round(float(conf), 4),
                orientation_deg=src.orientation_deg if src else None,
                axis_exit_x=src.axis_exit[0] if src and src.axis_exit else None,
                axis_exit_y=src.axis_exit[1] if src and src.axis_exit else None,
                visible_length_px=src.length_px if src else None,
                cam_dx=o.cam_dx, cam_dy=o.cam_dy, n_candidates=len(o.candidates), outlier_rejected=bool(outlier[k]),
            ))
        summary = [{"tracklet_id": t.tid, "start_obs": t.start, "end_obs": t.end, "frames": len(t.frames),
                    "score": round(t.score(), 3)} for t in sel]
        return TrackingResult(points, len(tracklets), summary, n_out)
