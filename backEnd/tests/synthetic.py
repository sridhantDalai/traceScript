"""Synthetic writing videos with exact ground truth for testing.

Scene: high-frequency teal texture (like the test video's curtain), a skin-
coloured hand blob, and a pale smooth pen protruding from the hand. The hand
and pen translate along a known path; the pen's free (upper) end position is
returned per frame. Frames listed in ``hide`` show the hand without the pen
(simulated occlusion).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SKIN_BGR = (130, 160, 210)
PEN_BGR = (222, 222, 216)


def texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.integers(90, 210, (h, w)).astype(np.uint8)
    v = cv2.GaussianBlur(v, (3, 3), 0)
    hsv = np.dstack([np.full((h, w), 92, np.uint8), np.full((h, w), 150, np.uint8), v])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def path(n: int, w: int, h: int) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    cx = 0.5 * w + 0.12 * w * np.sin(t) + 0.03 * w * np.sin(5 * t)
    cy = 0.55 * h + 0.05 * h * np.sin(2 * t)
    return np.column_stack([cx, cy])


def render_frame(bg: np.ndarray, grip: np.ndarray, pen: bool = True, pen_len: float = 60.0,
                 angle_deg: float = -80.0) -> tuple[np.ndarray, np.ndarray]:
    img = bg.copy()
    h, w = img.shape[:2]
    gx, gy = int(grip[0]), int(grip[1])
    # forearm + fist (skin)
    cv2.ellipse(img, (gx + 30, gy + 25), (55, 35), 10, 0, 360, SKIN_BGR, -1)
    cv2.rectangle(img, (gx + 30, gy + 30), (w, h), SKIN_BGR, -1)
    a = np.radians(angle_deg)
    free = np.array([gx + pen_len * np.cos(a), gy + pen_len * np.sin(a)])
    if pen:
        cv2.line(img, (gx + 8, gy + 20), (int(free[0]), int(free[1])), PEN_BGR, 9, cv2.LINE_AA)
    return img, free


def make_video(path_out: Path, n: int = 90, w: int = 320, h: int = 240, fps: float = 30.0,
               hide: set[int] | None = None, seed: int = 0) -> np.ndarray:
    """Write an mp4 and return the (n, 2) ground-truth free-end positions (NaN where hidden)."""
    hide = hide or set()
    bg = texture(h, w, seed)
    vw = cv2.VideoWriter(str(path_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened(), "cv2.VideoWriter could not open mp4v"
    gt = np.full((n, 2), np.nan)
    for i, g in enumerate(path(n, w, h)):
        img, free = render_frame(bg, g, pen=i not in hide)
        vw.write(img)
        if i not in hide:
            gt[i] = free
    vw.release()
    return gt
