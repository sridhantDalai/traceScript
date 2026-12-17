"""Experiment 1 — quantitative inspection of the test video.

Measures (per frame): timestamp, mean luminance, Laplacian sharpness (blur proxy),
inter-frame motion energy, global camera shift (phase correlation on the upper
background region), and MediaPipe hand detection. Writes a JSON summary and plots.

Run:  .venv/Scripts/python experiments/exp1_video_inspection.py ../testing/1.mp4
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "output" / "exp1"
MODEL = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"


def main(video_path: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video_path}")

    meta = {
        "fps_reported": cap.get(cv2.CAP_PROP_FPS),
        "frame_count_reported": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace"),
    }

    hand = None
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.3,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
        )
    except Exception as exc:  # noqa: BLE001
        print("MediaPipe unavailable:", exc)

    rows = []
    prev_gray = None
    prev_bg = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        row = {
            "frame": idx,
            "t_ms": t_ms,
            "luma": float(gray.mean()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            # sharpness in the lower (hand/pen) half only
            "sharpness_lower": float(cv2.Laplacian(gray[h // 2 :], cv2.CV_64F).var()),
        }
        bg = np.float32(gray[: h // 3, w // 4 :])  # curtain region, rarely occluded
        if prev_gray is not None:
            row["motion_energy"] = float(cv2.absdiff(gray, prev_gray).mean())
            (dx, dy), resp = cv2.phaseCorrelate(prev_bg, bg)
            row["cam_dx"], row["cam_dy"], row["cam_resp"] = float(dx), float(dy), float(resp)
        prev_gray, prev_bg = gray, bg

        if hand is not None:
            import mediapipe as mp

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hand.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(round(t_ms)))
            row["hands"] = len(res.hand_landmarks)
            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                row["hand_score"] = float(res.handedness[0][0].score)
                row["index_tip"] = [lm[8].x, lm[8].y]
                row["thumb_tip"] = [lm[4].x, lm[4].y]
        rows.append(row)
        idx += 1
    cap.release()

    t = np.array([r["t_ms"] for r in rows])
    dts = np.diff(t)
    summary = {
        **meta,
        "frames_decoded": len(rows),
        "duration_ms": float(t[-1] + (dts.mean() if len(dts) else 0)),
        "fps_measured": float(1000.0 / dts.mean()),
        "dt_ms_min": float(dts.min()),
        "dt_ms_max": float(dts.max()),
        "luma_mean": float(np.mean([r["luma"] for r in rows])),
        "luma_std": float(np.std([r["luma"] for r in rows])),
        "sharpness_median": float(np.median([r["sharpness"] for r in rows])),
        "sharpness_lower_median": float(np.median([r["sharpness_lower"] for r in rows])),
        "sharpness_lower_p10": float(np.percentile([r["sharpness_lower"] for r in rows], 10)),
        "camera_shift_px_abs_max": float(
            max(max(abs(r.get("cam_dx", 0)), abs(r.get("cam_dy", 0))) for r in rows)
        ),
        "camera_shift_px_abs_median": float(
            np.median([np.hypot(r["cam_dx"], r["cam_dy"]) for r in rows if "cam_dx" in r])
        ),
    }
    if hand is not None:
        det = [r["hands"] > 0 for r in rows]
        summary["hand_detect_rate"] = float(np.mean(det))
        summary["hand_detect_frames"] = int(np.sum(det))

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "per_frame.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    ts = t / 1000
    ax[0].plot(ts, [r["luma"] for r in rows]); ax[0].set_ylabel("mean luma")
    ax[1].plot(ts, [r["sharpness_lower"] for r in rows]); ax[1].set_ylabel("Laplacian var\n(lower half)")
    ax[2].plot(ts[1:], [r["motion_energy"] for r in rows[1:]]); ax[2].set_ylabel("|frame diff|")
    ax[3].plot(ts[1:], [r["cam_dx"] for r in rows[1:]], label="dx")
    ax[3].plot(ts[1:], [r["cam_dy"] for r in rows[1:]], label="dy")
    ax[3].set_ylabel("bg shift px"); ax[3].legend(); ax[3].set_xlabel("time (s)")
    fig.suptitle("Experiment 1 — video inspection (testing/1.mp4)")
    fig.tight_layout(); fig.savefig(OUT / "inspection.png", dpi=110)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2] / "testing" / "1.mp4"))
