from __future__ import annotations

import shutil

import cv2
from fastapi import APIRouter

from .. import __version__
from ..config import get_settings
from ..schemas.response import HealthResponse
from ..services.analysis_service import get_recognizer
from ..services.job_manager import get_job_manager

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    s = get_settings()
    comps: dict[str, dict] = {"opencv": {"available": True, "version": cv2.__version__},
                              "ffprobe": {"available": shutil.which("ffprobe") is not None}}
    try:
        import mediapipe as mp
        comps["mediapipe"] = {"available": True, "version": mp.__version__,
                              "hand_model_present": (s.models_dir / "hand_landmarker.task").is_file(),
                              "enabled": s.hand_landmarks_enabled, "role": "optional hand ROI prior only"}
    except Exception as exc:  # noqa: BLE001
        comps["mediapipe"] = {"available": False, "detail": type(exc).__name__}
    st = get_recognizer(s).status()
    comps["torch"] = {"available": st.device_info.get("torch_available", False), **st.device_info, "device": st.device}
    comps["recognizer"] = {"available": st.state == "ready", "state": st.state, "detail": st.detail,
                           "checkpoint": st.checkpoint,
                           "trained_on": (st.meta.get("training") or {}).get("dataset") if st.meta else None}
    core_ok = comps["opencv"]["available"]
    return HealthResponse(
        status="ok" if core_ok else "degraded", version=__version__, components=comps,
        jobs=get_job_manager().counts(),
        limits={"max_upload_mb": s.max_upload_mb, "max_frames": s.max_frames, "max_process_width": s.max_process_width,
                "max_concurrent_jobs": s.max_concurrent_jobs},
    )
