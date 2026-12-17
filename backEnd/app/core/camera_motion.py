"""Global camera-motion estimation (translation) from the static background.

Why: on the test video the camera drifts vertically by up to ~26 px over 10 s
(phase correlation and ECC agree within 0.1 px), which is comparable to the
pen's own vertical motion. Pen coordinates are therefore expressed in a
camera-stabilised frame: ``p_stab = p_image - shift(t)``.

Method: phase correlation (with a Hann window) of a background band of each
frame against a reference keyframe. When the correlation peak becomes weak the
keyframe is renewed and shifts are chained, so slow large drifts are handled.

Assumption (documented): the background motion is dominated by a small camera
*rotation* (tilt/pan), for which near (hand) and far (curtain) points shift by
the same image amount. A camera *translation* would shift near points more;
that case is not corrected.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraShift:
    dx: float
    dy: float
    response: float  # phase correlation peak (0..1); low = unreliable
    reliable: bool


class CameraMotionEstimator:
    def __init__(self, band: tuple[float, float] = (0.0, 0.5), min_response: float = 0.25,
                 rekey_response: float = 0.5, work_width: int = 480):
        self.band = band
        self.min_response = min_response
        self.rekey_response = rekey_response
        self.work_width = work_width
        self._key: np.ndarray | None = None
        self._key_offset = np.zeros(2)  # accumulated shift of the current keyframe vs. the first frame
        self._win: np.ndarray | None = None
        self._scale = 1.0
        self._last = np.zeros(2)

    def _prep(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        y0, y1 = int(self.band[0] * h), max(int(self.band[1] * h), int(self.band[0] * h) + 16)
        g = cv2.cvtColor(image[y0:y1], cv2.COLOR_BGR2GRAY)
        self._scale = min(1.0, self.work_width / w)
        if self._scale < 1.0:
            g = cv2.resize(g, (int(g.shape[1] * self._scale), int(g.shape[0] * self._scale)), interpolation=cv2.INTER_AREA)
        return np.float32(g)

    def update(self, image: np.ndarray) -> CameraShift:
        g = self._prep(image)
        if self._key is None:
            self._key = g
            self._win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            return CameraShift(0.0, 0.0, 1.0, True)
        (dx, dy), resp = cv2.phaseCorrelate(self._key, g, self._win)
        rel = np.array([dx, dy]) / self._scale
        total = self._key_offset + rel
        reliable = resp >= self.min_response
        if not reliable:
            total = self._last.copy()  # hold last good estimate rather than inventing one
        self._last = total
        if reliable and resp < self.rekey_response:
            self._key, self._key_offset = g, total.copy()
        return CameraShift(float(total[0]), float(total[1]), float(resp), bool(reliable))
