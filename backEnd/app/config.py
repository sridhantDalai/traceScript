"""Central configuration. Every value can be overridden with an environment
variable prefixed ``IHR_`` (e.g. ``IHR_MAX_PROCESS_WIDTH=640``) or a ``.env`` file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IHR_", env_file=BACKEND_ROOT / ".env", extra="ignore")

    # --- storage -----------------------------------------------------------
    data_dir: Path = BACKEND_ROOT / "outputs"
    models_dir: Path = BACKEND_ROOT / "models"
    upload_tmp_dir: Path = BACKEND_ROOT / "outputs" / "_uploads"
    max_upload_mb: int = 500
    keep_uploaded_videos: bool = False
    analysis_ttl_hours: float = 72.0  # results older than this are deleted at startup / periodically

    # --- API ---------------------------------------------------------------
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"]
    # any port on localhost / 127.0.0.1 (dev servers move ports); set to "" to disable
    cors_origin_regex: str | None = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"
    max_concurrent_jobs: int = 1  # video analysis is CPU heavy; 1 keeps a 16 GB machine responsive

    # --- video processing --------------------------------------------------
    max_process_width: int = 960  # frames wider than this are downscaled for processing
    max_frames: int = 20_000  # hard cap (≈11 min at 30 fps) to bound memory/time
    frame_step: int = 1  # process every Nth frame (1 = all; tracking quality drops quickly above 2)

    # --- camera motion compensation -----------------------------------------
    camera_motion_enabled: bool = True
    camera_motion_band: tuple[float, float] = (0.0, 0.5)  # vertical band (fraction of H) used as background
    camera_motion_min_response: float = 0.25  # phase-correlation peak below this => shift marked unreliable

    # --- pen detection / tracking ------------------------------------------
    hand_landmarks_enabled: bool = True  # MediaPipe hand ROI prior (optional; skipped if model missing)
    pen_smooth_std_max: float = 9.0  # max local std (grey levels) for "smooth barrel" pixels
    pen_sat_max: int = 90
    pen_val_min: int = 140
    pen_min_length_frac: float = 0.04  # of frame height
    pen_min_elongation: float = 2.5
    tracker_max_gap_frames: int = 5  # max consecutive frames bridged by prediction
    tracker_gate_frac: float = 0.12  # gating radius as fraction of frame diagonal
    visible_pen_end: str = "upper"  # "upper" (non-writing end) | "tip" — what the free end of the pen is

    # --- signal processing --------------------------------------------------
    smoothing_window_ms: float = 230.0
    smoothing_polyorder: int = 2
    pause_min_duration_ms: float = 120.0

    # --- recognition --------------------------------------------------------
    recognizer_checkpoint: str = "recognizer_bilstm_ctc.pt"
    use_cuda: bool = True  # used only if torch reports a CUDA device
    min_tracking_coverage_for_recognition: float = 0.8
    min_recognition_confidence: float = 0.5

    @property
    def analyses_dir(self) -> Path:
        return self.data_dir / "analyses"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.analyses_dir.mkdir(parents=True, exist_ok=True)
    s.upload_tmp_dir.mkdir(parents=True, exist_ok=True)
    return s
