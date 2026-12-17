import cv2
import numpy as np

from app.core.camera_motion import CameraMotionEstimator
from app.core.pen_detector import PenDetector, skin_mask
from app.core.pen_tracker import STATUS_DETECTED, STATUS_LOST, STATUS_PREDICTED, FrameObservation, PenTracker
from synthetic import render_frame, texture


def _track(path):
    cap = cv2.VideoCapture(str(path))
    det, cam = PenDetector(), CameraMotionEstimator()
    obs, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        s = cam.update(f)
        r = det.detect(f)
        obs.append(FrameObservation(i, cap.get(cv2.CAP_PROP_POS_MSEC), s.dx, s.dy, s.reliable, r.candidates, r.hand_detected))
        i += 1
    cap.release()
    return PenTracker(float(np.hypot(320, 240))).run(obs, 320, 240), obs


def test_skin_mask_finds_hand():
    img, _ = render_frame(texture(240, 320), np.array([160, 130]))
    m = skin_mask(img)
    assert 0.05 < (m > 0).mean() < 0.6
    assert (skin_mask(texture(240, 320)) > 0).mean() < 0.01  # textured background is not skin


def test_pen_detection_free_end_and_axis():
    img, free = render_frame(texture(240, 320), np.array([160, 130]), angle_deg=-80)
    r = PenDetector().detect(img)
    assert r.best is not None
    assert np.linalg.norm(np.array(r.best.free_end) - free) < 5.0
    # axis points from the free end towards the grip, i.e. downward here
    assert r.best.axis[1] > 0.8
    assert r.best.hand_contact > 0.5


def test_no_detection_without_hand():
    bg = texture(240, 320)
    img = bg.copy()
    cv2.line(img, (100, 60), (110, 140), (222, 222, 216), 9)  # a pen lying alone, not held
    assert PenDetector().detect(img).best is None


def test_no_pen_when_hidden():
    img, _ = render_frame(texture(240, 320), np.array([160, 130]), pen=False)
    assert PenDetector().detect(img).best is None


def test_hand_landmarks_are_not_pen_coordinates():
    # the detector must report the pen's end, which is far from the hand centroid
    img, free = render_frame(texture(240, 320), np.array([160, 130]))
    r = PenDetector().detect(img)
    ys, xs = np.nonzero(skin_mask(img))
    assert np.linalg.norm(np.array(r.best.free_end) - [xs.mean(), ys.mean()]) > 40


def test_tracking_accuracy_on_synthetic_video(synth_video):
    path, gt = synth_video
    tr, _ = _track(path)
    xy = np.array([[np.nan, np.nan] if p.x is None else [p.x, p.y] for p in tr.points])
    err = np.linalg.norm(xy - gt, axis=1)
    assert tr.coverage > 0.95
    assert np.nanmedian(err) < 3.0 and np.nanmax(err) < 8.0


def test_occlusion_handling_short_gap_bridged_long_gap_lost(synth_video_occluded):
    path, gt, hide = synth_video_occluded
    tr, _ = _track(path)
    st = [p.status for p in tr.points]
    # short (3-frame) occlusion: bridged by the motion model, flagged as predicted
    assert all(st[i] == STATUS_PREDICTED for i in range(30, 33))
    assert all(0 < tr.points[i].confidence < 0.5 for i in range(30, 33))
    # long (15-frame) occlusion exceeds max_gap: no coordinates are invented
    assert all(st[i] == STATUS_LOST for i in range(55, 70))
    assert all(tr.points[i].x is None and tr.points[i].confidence == 0.0 for i in range(55, 70))
    # visible frames are detected again after the gap
    assert sum(st[i] == STATUS_DETECTED for i in range(70, 90)) >= 18


def test_camera_shift_estimation():
    bg = texture(240, 320, seed=3)
    cam = CameraMotionEstimator(band=(0.0, 1.0), work_width=320)
    cam.update(bg)
    shifted = np.roll(bg, (4, -3), axis=(0, 1))  # content moves down 4, left 3
    s = cam.update(shifted)
    assert s.reliable
    assert abs(s.dx - (-3)) < 0.6 and abs(s.dy - 4) < 0.6
