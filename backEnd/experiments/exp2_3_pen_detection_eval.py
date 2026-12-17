"""Experiments 2 & 3 — pen detection / pen-end estimation, compared on hand-annotated frames.

Methods
  A  colour threshold (low saturation, bright) → longest elongated blob → topmost point
  B  smooth-barrel detector (app.core.pen_detector), best candidate per frame, no tracking
  C  full pipeline: camera compensation + detector + tracklet selection + Kalman/RTS
  D  OpenCV CSRT box tracker initialised (manually) on the ground-truth box in frame 0
  E  pyramidal Lucas–Kanade point tracking initialised on the ground-truth point in frame 0
  F  MediaPipe index-fingertip landmark used as a pen proxy (to show why this is wrong)

Ground truth: experiments/ground_truth_pen_top.json (16 frames, ±~4 px, agent-annotated).
Writes experiments/output/exp2_3/results.json and an overlay contact sheet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.camera_motion import CameraMotionEstimator  # noqa: E402
from app.core.pen_detector import PenDetector  # noqa: E402
from app.core.pen_tracker import FrameObservation, PenTracker  # noqa: E402

OUT = ROOT / "experiments" / "output" / "exp2_3"
VIDEO = ROOT.parent / "testing" / "1.mp4"
GT = {int(k): np.array(v, float) for k, v in json.loads((ROOT / "experiments" / "ground_truth_pen_top.json").read_text())["frames"].items()}
FAIL_PX = 25.0


def load_frames():
    cap = cv2.VideoCapture(str(VIDEO))
    F, T = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        F.append(f)
        T.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    return F, T


def method_a(F):
    out = []
    for f in F:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 1] < 90) & (hsv[..., 2] > 140)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        best, bl = None, 0
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 40 or (x <= 1 and a > 5000):
                continue
            ys, xs = np.nonzero(lab == i)
            pts = np.column_stack([xs, ys]).astype(float)
            ev = np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T) + 1e-6 * np.eye(2))
            el = np.sqrt(ev[1] / ev[0])
            L = 4 * np.sqrt(ev[1])
            if el > 3 and L > bl:
                bl, best = L, pts[np.argmin(pts[:, 1])]
        out.append(best)
    return out


def method_b(F):
    d = PenDetector()
    return [(np.array(r.best.free_end) if (r := d.detect(f)).best else None) for f in F]


def method_c(F, T):
    d, cm = PenDetector(), CameraMotionEstimator()
    obs = []
    for i, (f, t) in enumerate(zip(F, T)):
        s = cm.update(f)
        r = d.detect(f)
        obs.append(FrameObservation(i, t, s.dx, s.dy, s.reliable, r.candidates, r.hand_detected))
    h, w = F[0].shape[:2]
    res = PenTracker(float(np.hypot(w, h))).run(obs, w, h)
    pts = [None if p.x is None else np.array([p.x, p.y]) for p in res.points]
    return pts, res


def method_d(F):
    g0 = GT[0]
    tr = cv2.TrackerCSRT_create()
    box = (int(g0[0] - 15), int(g0[1] - 5), 30, 60)  # box hanging below the pen end
    tr.init(F[0], box)
    out = [g0.copy()]
    for f in F[1:]:
        ok, b = tr.update(f)
        out.append(np.array([b[0] + 15, b[1] + 5]) if ok else None)
    return out


def method_e(F):
    p = GT[0].reshape(1, 1, 2).astype(np.float32)
    prev = cv2.cvtColor(F[0], cv2.COLOR_BGR2GRAY)
    out = [GT[0].copy()]
    alive = True
    for f in F[1:]:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if alive:
            p2, st, err = cv2.calcOpticalFlowPyrLK(prev, g, p, None, winSize=(21, 21), maxLevel=3)
            alive = bool(st[0, 0])
            p = p2 if alive else p
        out.append(p[0, 0].astype(float).copy() if alive else None)
        prev = g
    return out


def method_f():
    rows = json.loads((ROOT / "experiments" / "output" / "exp1" / "per_frame.json").read_text())
    W, H = 848, 478
    return [np.array([r["index_tip"][0] * W, r["index_tip"][1] * H]) if r.get("index_tip") else None for r in rows]


def evaluate(name, pts):
    errs, missing = {}, 0
    for k, g in GT.items():
        p = pts[k]
        if p is None:
            missing += 1
            errs[k] = None
        else:
            errs[k] = float(np.linalg.norm(np.asarray(p, float) - g))
    e = np.array([v for v in errs.values() if v is not None])
    return {
        "method": name,
        "frames_with_estimate": int(sum(p is not None for p in pts)),
        "frames_total": len(pts),
        "annotated_frames": len(GT),
        "annotated_missing": missing,
        "median_err_px": float(np.median(e)) if len(e) else None,
        "mean_err_px": float(e.mean()) if len(e) else None,
        "max_err_px": float(e.max()) if len(e) else None,
        f"failures_gt_{int(FAIL_PX)}px": int((e > FAIL_PX).sum()) + missing,
        "per_frame_err_px": {str(k): (None if v is None else round(v, 1)) for k, v in errs.items()},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    F, T = load_frames()
    res_c_pts, res_c = method_c(F, T)
    results = [
        evaluate("A_colour_threshold", method_a(F)),
        evaluate("B_smooth_barrel_detector_single_frame", method_b(F)),
        evaluate("C_full_tracker(camera+detector+tracklets+kalman)", res_c_pts),
        evaluate("D_CSRT_init_on_ground_truth", method_d(F)),
        evaluate("E_LucasKanade_init_on_ground_truth", method_e(F)),
        evaluate("F_mediapipe_index_tip_as_proxy", method_f()),
    ]
    from collections import Counter
    status = Counter(p.status for p in res_c.points)
    extra = {"tracker_status_counts": dict(status), "tracker_outliers_rejected": res_c.rejected_outliers,
             "tracker_tracklets": res_c.n_tracklets, "tracker_selected": res_c.selected_tracklets}
    (OUT / "results.json").write_text(json.dumps({"results": results, "tracker": extra}, indent=2))
    for r in results:
        print(f"{r['method']:<52} est {r['frames_with_estimate']:>3}/{r['frames_total']}  median {r['median_err_px']}  max {r['max_err_px']}  fails {r[f'failures_gt_{int(FAIL_PX)}px']}")
    print(extra)
    # overlay sheet for the full tracker
    tiles = []
    for k in sorted(GT):
        v = F[k][200:478, 180:560].copy()
        g = GT[k] - (180, 200)
        cv2.drawMarker(v, tuple(int(a) for a in g), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        p = res_c_pts[k]
        if p is not None:
            cv2.circle(v, tuple(int(a) for a in (p - (180, 200))), 6, (0, 0, 255), 2)
        cv2.putText(v, f"f{k} {res_c.points[k].status}", (5, 18), 0, 0.55, (0, 0, 255), 2)
        tiles.append(v)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]
    cv2.imwrite(str(OUT / "tracker_vs_gt.jpg"), cv2.resize(np.vstack(rows), None, fx=0.75, fy=0.75))


if __name__ == "__main__":
    main()
