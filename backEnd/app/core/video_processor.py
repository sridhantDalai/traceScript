"""Video decoding with timestamp preservation, downscaling and failure handling.

OpenCV's FFmpeg backend is used for decoding. After ``read()``,
``CAP_PROP_POS_MSEC`` returns the presentation timestamp of the frame just
decoded (verified against ffprobe on the test video), so original — possibly
variable — frame timing is preserved instead of assuming ``index / fps``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


class VideoDecodeError(RuntimeError):
    """Raised when a file cannot be opened or contains no decodable frames."""


@dataclass
class VideoMetadata:
    path: str
    width: int
    height: int
    fps_reported: float
    frame_count_reported: int
    duration_s_reported: float
    codec: str
    process_width: int
    process_height: int
    scale: float  # process / original
    # filled after a full decode pass
    frames_decoded: int = 0
    duration_s_measured: float = 0.0
    fps_measured: float = 0.0
    frame_interval_ms_min: float = 0.0
    frame_interval_ms_max: float = 0.0
    variable_frame_rate: bool = False
    decode_errors: int = 0
    truncated: bool = False
    has_audio: bool | None = None
    container: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Frame:
    index: int  # index in the original stream
    timestamp_ms: float
    image: np.ndarray  # BGR, at processing resolution


def ffprobe_info(path: str | Path) -> dict | None:
    """Optional container/audio information via ffprobe (None if ffprobe is absent)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if out.returncode != 0:
            return None
        return json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


class VideoReader:
    """Context-managed frame iterator.

    >>> with VideoReader("clip.mp4", max_width=960) as vr:
    ...     for frame in vr.frames():
    ...         ...
    """

    def __init__(self, path: str | Path, max_width: int = 960, frame_step: int = 1, max_frames: int | None = None):
        self.path = str(path)
        self.max_width = max_width
        self.frame_step = max(1, int(frame_step))
        self.max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None
        self.metadata: VideoMetadata | None = None

    # -- lifecycle --------------------------------------------------------
    def open(self) -> "VideoReader":
        if not Path(self.path).is_file():
            raise VideoDecodeError(f"file not found: {self.path}")
        if Path(self.path).stat().st_size == 0:
            raise VideoDecodeError("file is empty")
        cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            raise VideoDecodeError("could not open video (unsupported or corrupted container)")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            cap.release()
            raise VideoDecodeError("video stream has no valid resolution")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = fourcc.to_bytes(4, "little").decode("ascii", errors="replace").strip("\x00") if fourcc else "unknown"
        scale = min(1.0, self.max_width / w)
        pw, ph = int(round(w * scale)), int(round(h * scale))
        self.metadata = VideoMetadata(
            path=self.path, width=w, height=h, fps_reported=fps, frame_count_reported=n,
            duration_s_reported=(n / fps) if fps > 0 else 0.0, codec=codec,
            process_width=pw, process_height=ph, scale=scale,
        )
        probe = ffprobe_info(self.path)
        if probe:
            streams = probe.get("streams", [])
            self.metadata.has_audio = any(s.get("codec_type") == "audio" for s in streams)
            self.metadata.container = probe.get("format", {}).get("format_name")
            vs = next((s for s in streams if s.get("codec_type") == "video"), {})
            self.metadata.extra = {k: vs.get(k) for k in ("codec_name", "profile", "pix_fmt", "avg_frame_rate", "r_frame_rate") if k in vs}
            rot = next((sd.get("rotation") for sd in vs.get("side_data_list", []) if "rotation" in sd), None)
            if rot is not None:
                self.metadata.extra["rotation"] = rot
        self._cap = cap
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoReader":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- decoding -----------------------------------------------------------
    def frames(self) -> Iterator[Frame]:
        if self._cap is None or self.metadata is None:
            self.open()
        assert self._cap is not None and self.metadata is not None
        md = self.metadata
        fallback_dt = 1000.0 / md.fps_reported if md.fps_reported > 0 else 33.333
        idx = -1
        yielded = 0
        consecutive_failures = 0
        last_ts = -1.0
        timestamps: list[float] = []
        while True:
            ok = self._cap.grab()
            if not ok:
                # distinguish clean EOF from a mid-stream failure
                pos = self._cap.get(cv2.CAP_PROP_POS_FRAMES)
                if md.frame_count_reported and pos < md.frame_count_reported - 1 and consecutive_failures < 3:
                    consecutive_failures += 1
                    md.decode_errors += 1
                    continue
                if md.frame_count_reported and idx + 1 < md.frame_count_reported * 0.98:
                    md.truncated = True
                break
            consecutive_failures = 0
            idx += 1
            if self.max_frames is not None and yielded >= self.max_frames:
                md.truncated = True
                break
            ts = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            if not np.isfinite(ts) or ts < 0 or (ts <= last_ts and idx > 0):
                ts = last_ts + fallback_dt if last_ts >= 0 else idx * fallback_dt
            last_ts = ts
            timestamps.append(ts)
            if idx % self.frame_step:
                continue
            ok, img = self._cap.retrieve()
            if not ok or img is None:
                md.decode_errors += 1
                continue
            if md.scale < 1.0:
                img = cv2.resize(img, (md.process_width, md.process_height), interpolation=cv2.INTER_AREA)
            yielded += 1
            yield Frame(idx, ts, img)

        md.frames_decoded = len(timestamps)
        if len(timestamps) >= 2:
            dts = np.diff(timestamps)
            md.fps_measured = float(1000.0 / dts.mean())
            md.duration_s_measured = float((timestamps[-1] + dts.mean()) / 1000.0)
            md.frame_interval_ms_min = float(dts.min())
            md.frame_interval_ms_max = float(dts.max())
            md.variable_frame_rate = bool((dts.max() - dts.min()) > 0.1 * dts.mean())
        elif len(timestamps) == 1:
            md.duration_s_measured = fallback_dt / 1000.0
        if md.frames_decoded == 0:
            raise VideoDecodeError("video contains no decodable frames")


def probe_video(path: str | Path, max_width: int = 960) -> VideoMetadata:
    """Open + read header metadata only (no full decode)."""
    with VideoReader(path, max_width=max_width) as vr:
        assert vr.metadata is not None
        return vr.metadata
