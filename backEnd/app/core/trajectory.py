"""Per-frame trajectory records and their CSV / JSON serialisation.

Coordinate systems
  * ``x_img, y_img``: pixel position of the tracked pen point in the original
    video frame (original resolution, y down).
  * ``x, y``: camera-stabilised position in original-resolution pixels
    (image position minus estimated camera shift; frame 0 is the reference).
  * ``x_norm, y_norm``: stabilised position divided by frame width / height.
  * ``*_smooth``, velocities, accelerations: from Savitzky–Golay on stabilised
    coordinates, per contiguous tracked run (never across ``lost`` gaps).
Timestamps are the original presentation timestamps of the video.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .pen_tracker import TrackingResult
from .signal_processing import Kinematics


@dataclass
class TrajectorySample:
    frame_index: int
    timestamp_ms: float
    tracking_status: str  # detected | predicted | lost
    confidence: float
    x_img: float | None
    y_img: float | None
    x: float | None
    y: float | None
    x_norm: float | None
    y_norm: float | None
    x_smooth: float | None
    y_smooth: float | None
    vx: float | None
    vy: float | None
    speed: float | None
    ax: float | None
    ay: float | None
    acceleration: float | None
    direction_deg: float | None  # heading, math convention (0 = +x, 90 = up)
    curvature: float | None
    pen_orientation_deg: float | None  # image-plane angle of the pen axis (free end → grip)
    axis_exit_x: float | None  # where the pen axis leaves the frame beyond the grip
    axis_exit_y: float | None
    visible_pen_length_px: float | None
    camera_dx: float
    camera_dy: float
    segment_kind: str = ""  # movement | pause | tracking_gap
    segment_id: int = -1
    pen_state: str = "unknown"


FIELDNAMES = [f.name for f in fields(TrajectorySample)]


def _f(v, nd=3):
    if v is None:
        return None
    v = float(v)
    return None if not math.isfinite(v) else round(v, nd)


def build_samples(tr: TrackingResult, kin: Kinematics, inv_scale: float, frame_w: int, frame_h: int) -> list[TrajectorySample]:
    """Combine tracking (processing resolution) and kinematics into records at
    original resolution. ``inv_scale`` = original / processing."""
    s = inv_scale
    out = []
    for i, p in enumerate(tr.points):
        ok = p.x is not None
        xs = p.x_stab * s if ok else None
        ys = p.y_stab * s if ok else None
        out.append(TrajectorySample(
            frame_index=p.frame_index, timestamp_ms=round(p.timestamp_ms, 3), tracking_status=p.status,
            confidence=p.confidence,
            x_img=_f(p.x * s if ok else None, 2), y_img=_f(p.y * s if ok else None, 2),
            x=_f(xs, 2), y=_f(ys, 2),
            x_norm=_f(xs / frame_w if ok else None, 5), y_norm=_f(ys / frame_h if ok else None, 5),
            x_smooth=_f(kin.x[i] * s, 2) if ok else None, y_smooth=_f(kin.y[i] * s, 2) if ok else None,
            vx=_f(kin.vx[i] * s, 2) if ok else None, vy=_f(kin.vy[i] * s, 2) if ok else None,
            speed=_f(kin.speed[i] * s, 2) if ok else None,
            ax=_f(kin.ax[i] * s, 1) if ok else None, ay=_f(kin.ay[i] * s, 1) if ok else None,
            acceleration=_f(kin.accel[i] * s, 1) if ok else None,
            direction_deg=_f(kin.direction_deg[i], 2) if ok else None,
            curvature=_f(kin.curvature[i] / s, 6) if ok else None,
            pen_orientation_deg=_f(p.orientation_deg, 2),
            axis_exit_x=_f(p.axis_exit_x * s if p.axis_exit_x is not None else None, 2),
            axis_exit_y=_f(p.axis_exit_y * s if p.axis_exit_y is not None else None, 2),
            visible_pen_length_px=_f(p.visible_length_px * s if p.visible_length_px is not None else None, 1),
            camera_dx=round(p.cam_dx * s, 3), camera_dy=round(p.cam_dy * s, 3),
        ))
    return out


def write_csv(samples: list[TrajectorySample], path: Path) -> Path:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        w.writeheader()
        for s in samples:
            w.writerow({k: ("" if v is None else v) for k, v in asdict(s).items()})
    return path


def write_json(samples: list[TrajectorySample], path: Path, meta: dict) -> Path:
    path.write_text(json.dumps({"meta": meta, "fields": FIELDNAMES, "samples": [asdict(s) for s in samples]}))
    return path


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def arrays(samples: list[TrajectorySample]) -> dict[str, np.ndarray]:
    def col(name):
        return np.array([np.nan if getattr(s, name) is None else getattr(s, name) for s in samples], float)

    return {n: col(n) for n in ("timestamp_ms", "x", "y", "x_smooth", "y_smooth", "speed", "confidence")}
