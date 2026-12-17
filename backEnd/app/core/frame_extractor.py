"""Per-frame quality measurements and representative frame sampling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FrameQuality:
    index: int
    timestamp_ms: float
    luma_mean: float
    sharpness: float  # variance of Laplacian (higher = sharper; motion blur lowers it)
    motion_energy: float  # mean |I_t - I_{t-1}| (0 for the first frame)


class FrameQualityMeter:
    """Cheap per-frame statistics computed on a downscaled grey image."""

    def __init__(self, work_width: int = 320):
        self.work_width = work_width
        self._prev: np.ndarray | None = None

    def measure(self, index: int, timestamp_ms: float, image: np.ndarray) -> FrameQuality:
        h, w = image.shape[:2]
        s = min(1.0, self.work_width / w)
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if s < 1.0:
            g = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        motion = float(cv2.absdiff(g, self._prev).mean()) if self._prev is not None and self._prev.shape == g.shape else 0.0
        self._prev = g
        return FrameQuality(index, timestamp_ms, float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var()), motion)


def representative_indices(n_frames: int, k: int = 8) -> list[int]:
    if n_frames <= 0:
        return []
    k = min(k, n_frames)
    return sorted({int(round(i)) for i in np.linspace(0, n_frames - 1, k)})


def save_frame(image: np.ndarray, path: Path, max_width: int = 640, quality: int = 85) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    if w > max_width:
        image = cv2.resize(image, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return path
