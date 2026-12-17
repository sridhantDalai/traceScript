"""Writing-instrument detection and pen-end / axis estimation from a single frame.

Approach (chosen after Experiment 2, see EXPERIMENT_REPORT.md):

1.  Skin segmentation (YCrCb box rule) → hand / forearm mask.
2.  Pen-barrel candidate pixels = locally *smooth* (low grey-level std in a 7×7
    window) ∧ low saturation ∧ bright ∧ not skin. A transparent / light pen
    barrel is a smooth bright strip, whereas textured backgrounds (the curtain
    in the test video) have high local variance.
3.  Connected components of candidates are scored as pens by geometry:
    elongation (PCA axis ratio), visible length, width, and *attachment to the
    hand* (a pen is held, so one end must touch the skin mask).
4.  For the winning component the pen axis is fitted by PCA. The *free end*
    is the axis extreme farthest from the hand; the other extreme is where the
    barrel disappears into the grip. The axis is extended through the grip to
    the frame border ("axis exit point").

What this does NOT do: it does not see the writing tip when the tip is hidden
by the fingers or outside the frame. The free end is reported as whichever
physical end the caller declares (``visible_pen_end``: ``"upper"`` for the
non-writing end, ``"tip"`` for setups where the tip itself protrudes into
view). Hand landmarks are only used, if available, as a region prior — never as
pen coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PenCandidate:
    free_end: tuple[float, float]  # (x, y) processing-resolution pixels
    grip_end: tuple[float, float]
    axis: tuple[float, float]  # unit vector from free end towards grip
    centroid: tuple[float, float]
    length_px: float
    width_px: float
    elongation: float
    area_px: int
    hand_contact: float  # 0..1 how well the grip end touches the hand mask
    orientation_deg: float  # angle of axis (free→grip) w.r.t. +x, image coords (y down)
    axis_exit: tuple[float, float] | None  # where the axis leaves the frame beyond the grip
    score: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class DetectionResult:
    candidates: list[PenCandidate] = field(default_factory=list)
    hand_mask_area_frac: float = 0.0
    hand_detected: bool = False

    @property
    def best(self) -> PenCandidate | None:
        return self.candidates[0] if self.candidates else None


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Classic YCrCb skin box (Chai & Ngan 1999 style), cleaned morphologically."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycc, (0, 135, 80), (255, 180, 135))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    # keep only sizeable blobs (hands/arms), drop skin-coloured specks in the background
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    min_area = 0.004 * m.size
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def local_std(gray: np.ndarray, k: int = 7) -> np.ndarray:
    g = gray.astype(np.float32)
    m = cv2.blur(g, (k, k))
    return np.sqrt(np.maximum(cv2.blur(g * g, (k, k)) - m * m, 0.0))


def _axis_exit(p: np.ndarray, u: np.ndarray, w: int, h: int) -> tuple[float, float] | None:
    """First intersection of ray p + t·u (t>0) with the image border."""
    ts = []
    for coord, d, lim in ((p[0], u[0], w - 1), (p[1], u[1], h - 1)):
        if abs(d) > 1e-6:
            for edge in (0, lim):
                t = (edge - coord) / d
                if t > 0:
                    ts.append(t)
    if not ts:
        return None
    t = min(ts)
    q = p + t * u
    return float(np.clip(q[0], 0, w - 1)), float(np.clip(q[1], 0, h - 1))


class PenDetector:
    def __init__(self, smooth_std_max: float = 9.0, sat_max: int = 90, val_min: int = 140,
                 min_length_frac: float = 0.04, min_elongation: float = 2.5,
                 max_width_frac: float = 0.08, max_candidates: int = 5):
        self.smooth_std_max = smooth_std_max
        self.sat_max = sat_max
        self.val_min = val_min
        self.min_length_frac = min_length_frac
        self.min_elongation = min_elongation
        self.max_width_frac = max_width_frac
        self.max_candidates = max_candidates

    # -- masks ------------------------------------------------------------
    def candidate_mask(self, bgr: np.ndarray, skin: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        smooth = local_std(gray) < self.smooth_std_max
        pale = (hsv[..., 1] < self.sat_max) & (hsv[..., 2] > self.val_min)
        not_skin = cv2.dilate(skin, np.ones((3, 3), np.uint8)) == 0
        m = (smooth & pale & not_skin).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 7)))
        return m

    # -- main ---------------------------------------------------------------
    def detect(self, bgr: np.ndarray, roi_prior: tuple[int, int, int, int] | None = None) -> DetectionResult:
        h, w = bgr.shape[:2]
        skin = skin_mask(bgr)
        res = DetectionResult(hand_mask_area_frac=float((skin > 0).mean()))
        res.hand_detected = res.hand_mask_area_frac > 0.01
        if not res.hand_detected:
            return res  # a pen that is not held is not a writing pen
        cand = self.candidate_mask(bgr, skin)
        # distance (px) of every pixel to the nearest skin pixel
        dist_to_skin = cv2.distanceTransform(255 - skin, cv2.DIST_L2, 3)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(cand, 8)
        min_len = self.min_length_frac * h
        # --- 1. elementary strip-like components ---------------------------
        segs: list[dict] = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 12 or max(bw, bh) < 0.25 * min_len:
                continue
            touches = (x <= 1) + (y <= 1) + (x + bw >= w - 1) + (y + bh >= h - 1)
            if touches and area > 0.02 * h * w:
                continue  # large smooth regions touching the border (walls, sky, paper) are not pens
            ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
            pts = np.column_stack([xs + x, ys + y]).astype(np.float64)
            c = pts.mean(0)
            ev, evec = np.linalg.eigh(np.cov((pts - c).T) + np.eye(2) * 1e-6)
            if np.sqrt(ev[1] / ev[0]) < 2.0:
                continue
            segs.append({"pts": pts, "c": c, "u": evec[:, 1], "len": 4 * np.sqrt(ev[1]), "wid": 4 * np.sqrt(ev[0])})
        # --- 2. merge collinear segments (barrel split by fingers / print / glare)
        groups: list[list[int]] = []
        used = [False] * len(segs)
        for a in sorted(range(len(segs)), key=lambda k: -segs[k]["len"]):
            if used[a]:
                continue
            used[a] = True
            grp = [a]
            ua, ca = segs[a]["u"], segs[a]["c"]
            for b in range(len(segs)):
                if used[b]:
                    continue
                ub, cb = segs[b]["u"], segs[b]["c"]
                if abs(float(ua @ ub)) < np.cos(np.radians(12)):
                    continue
                d = cb - ca
                perp = abs(d[0] * ua[1] - d[1] * ua[0])
                if perp >= 0.5 * max(segs[a]["wid"], segs[b]["wid"]) + 4:
                    continue
                if self._gap_explained(segs[a], segs[b], ua, skin, cand, h):
                    used[b] = True
                    grp.append(b)
            groups.append(grp)
        out: list[PenCandidate] = []
        for grp in groups:
            pts = np.vstack([segs[g]["pts"] for g in grp])
            area = len(pts)
            x, y = pts.min(0).astype(int)
            bw, bh = (pts.max(0) - pts.min(0) + 1).astype(int)
            if area < 0.25 * min_len * 2 or max(bw, bh) < min_len * 0.8:
                continue
            c = pts.mean(0)
            cov = np.cov((pts - c).T)
            evals, evecs = np.linalg.eigh(cov)
            major, minor = np.sqrt(max(evals[1], 1e-9)), np.sqrt(max(evals[0], 1e-9))
            elong = major / minor
            if elong < self.min_elongation:
                continue
            u = evecs[:, 1]
            proj = (pts - c) @ u
            lo, hi = np.percentile(proj, 1), np.percentile(proj, 99)
            length = hi - lo
            width = 4.0 * minor  # ±2σ of a uniform strip ≈ full width
            if length < min_len or width > self.max_width_frac * w * 2:
                continue
            e1, e2 = c + lo * u, c + hi * u
            d1 = float(dist_to_skin[int(np.clip(e1[1], 0, h - 1)), int(np.clip(e1[0], 0, w - 1))])
            d2 = float(dist_to_skin[int(np.clip(e2[1], 0, h - 1)), int(np.clip(e2[0], 0, w - 1))])
            free, grip, dg, df = (e1, e2, d2, d1) if d1 >= d2 else (e2, e1, d1, d2)
            contact_tol = 0.04 * h
            hand_contact = float(np.clip(1.0 - dg / (3 * contact_tol), 0.0, 1.0))
            if hand_contact <= 0.0:
                continue  # not held
            # a held pen protrudes from the hand; highlights along the hand's rim do not
            protrusion = df / h
            if protrusion < 0.03:
                continue
            axis = grip - free
            axis /= (np.linalg.norm(axis) + 1e-9)
            score = (
                0.30 * min(1.0, elong / 6.0)
                + 0.20 * min(1.0, length / (3 * min_len))
                + 0.25 * hand_contact
                + 0.15 * min(1.0, protrusion / 0.12)
                + 0.10 * min(1.0, area / (length * max(width, 1.0)))  # fill ratio of the strip
            )
            if roi_prior is not None:
                rx, ry, rw, rh = roi_prior
                inside = rx <= free[0] <= rx + rw and ry <= free[1] <= ry + rh
                score *= 1.0 if inside else 0.7
            out.append(PenCandidate(
                free_end=(float(free[0]), float(free[1])), grip_end=(float(grip[0]), float(grip[1])),
                axis=(float(axis[0]), float(axis[1])), centroid=(float(c[0]), float(c[1])),
                length_px=float(length), width_px=float(width), elongation=float(elong), area_px=int(area),
                hand_contact=hand_contact, orientation_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))),
                axis_exit=_axis_exit(grip, axis, w, h), score=float(score), bbox=(int(x), int(y), int(bw), int(bh)),
            ))
        out.sort(key=lambda p: p.score, reverse=True)
        out = out[: self.max_candidates]
        if out:
            tex = cv2.GaussianBlur(local_std(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5), (5, 5), 0)
            for c in out:
                self._refine_free_end(c, tex)
                # an end lying on the frame border is not an observed end (object continues outside)
                m = 0.015 * max(w, h)
                fx, fy = c.free_end
                if fx < m or fy < m or fx > w - 1 - m or fy > h - 1 - m:
                    c.score *= 0.3
            out.sort(key=lambda p: p.score, reverse=True)
        res.candidates = out
        return res

    @staticmethod
    def _gap_explained(sa: dict, sb: dict, u: np.ndarray, skin: np.ndarray, cand: np.ndarray, h: int) -> bool:
        """Two collinear strips belong to one pen only if the gap between them is
        short (print/glare on the barrel) or covered by skin (fingers occluding the
        barrel). Without this rule a near-vertical pen merges with vertical
        background stripes (observed on the test video)."""
        pa = (sa["pts"] - sa["c"]) @ u
        pb = (sb["pts"] - sa["c"]) @ u
        if pb.min() > pa.max():
            g0, g1 = pa.max(), pb.min()
        elif pa.min() > pb.max():
            g0, g1 = pb.max(), pa.min()
        else:
            return True  # overlapping along the axis
        gap = g1 - g0
        if gap <= max(10.0, 1.5 * max(sa["wid"], sb["wid"])):
            return True
        if gap > 0.35 * h:
            return False
        hh, ww = skin.shape
        ts = np.linspace(g0, g1, max(3, int(gap // 2)))
        pts = sa["c"][None, :] + ts[:, None] * u[None, :]
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, ww - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, hh - 1)
        covered = (skin[yi, xi] > 0) | (cand[yi, xi] > 0)
        return bool(covered.mean() >= 0.7)

    def _refine_free_end(self, c: PenCandidate, tex: np.ndarray, ratio: float = 0.75) -> None:
        """Extend the free end outward along the axis while the background texture
        inside the pen corridor stays clearly lower than in flanking corridors.

        A transparent barrel acts as a cylindrical lens that blurs what is behind
        it, so its full extent is visible as a low-texture strip even where its
        colour matches the background (Experiment 3: median free-end error
        10.9 px → 6.9 px on 16 annotated frames).
        """
        h, w = tex.shape
        u = -np.asarray(c.axis)  # outward from the grip
        nrm = np.array([-u[1], u[0]])
        p0 = np.asarray(c.free_end)
        wd = float(np.clip(c.width_px, 8.0, 0.05 * w))
        max_steps = int(min(0.6 * c.length_px + 10, 0.1 * h))  # bounded extension

        def at(q: np.ndarray) -> float:
            return float(tex[int(np.clip(round(q[1]), 0, h - 1)), int(np.clip(round(q[0]), 0, w - 1))])

        last, miss = 0, 0
        for s in range(max_steps):
            p = p0 + u * s
            if not (0 <= p[0] < w and 0 <= p[1] < h):
                break
            inside = (at(p - nrm * wd * 0.25) + at(p) + at(p + nrm * wd * 0.25)) / 3
            flank = (at(p + nrm * wd * 1.3) + at(p - nrm * wd * 1.3)) / 2
            if inside < ratio * flank:
                last, miss = s, 0
            else:
                miss += 1
                if miss >= 4:
                    break
        if last:
            q = p0 + u * last
            c.free_end = (float(q[0]), float(q[1]))
            c.length_px += float(last)


class HandRoiPrior:
    """Optional MediaPipe hand bounding box, used ONLY to weight pen candidates.

    Hand landmarks are not pen coordinates; on the test video MediaPipe found a
    hand in 3/300 frames (close-up cropped fist), so this prior is best-effort.
    """

    def __init__(self, model_path: str):
        import mediapipe as mp  # noqa: F401  (import check)
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3,
        ))
        self._last_ts = -1

    def __call__(self, bgr: np.ndarray, timestamp_ms: float) -> tuple[int, int, int, int] | None:
        ts = int(round(timestamp_ms))
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = self._lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        if not r.hand_landmarks:
            return None
        h, w = bgr.shape[:2]
        xs = [p.x * w for p in r.hand_landmarks[0]]
        ys = [p.y * h for p in r.hand_landmarks[0]]
        pad = 0.15 * max(w, h)
        x0, y0 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        return int(x0), int(y0), int(min(w, max(xs) + pad) - x0), int(min(h, max(ys) + pad) - y0)

    def close(self) -> None:
        self._lm.close()
