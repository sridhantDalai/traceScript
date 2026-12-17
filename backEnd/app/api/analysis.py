from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from ..config import get_settings
from ..core.video_processor import VideoDecodeError, probe_video
from ..schemas.request import ALLOWED_EXTENSIONS, AnalysisParams
from ..schemas.response import AnalysisJob, ArtifactInfo, VisualizationList
from ..services.analysis_service import AnalysisOptions
from ..services.job_manager import get_job_manager

router = APIRouter(tags=["analysis"])
CHUNK = 1 << 20

ARTIFACT_DESCRIPTIONS = {
    "trajectory_raw_vs_smoothed.png": "Raw vs Savitzky–Golay-smoothed tracked point (camera-stabilised).",
    "time_series.png": "x, y, speed, acceleration, confidence and camera shift versus time with pauses/gaps shaded.",
    "reconstruction.png": "Reconstructed motion of the tracked pen point (not the written text).",
    "direction_rose.png": "Distance-weighted movement direction distribution.",
    "track_overlay_last_frame.jpg": "Tracked point path drawn over the last frame (image coordinates).",
}


def _links(aid: str) -> dict:
    base = f"/api/analyze/{aid}"
    return {"self": base, "trajectory_json": f"{base}/trajectory", "trajectory_csv": f"{base}/trajectory?format=csv",
            "analytics": f"{base}/analytics", "visualization": f"{base}/visualization"}


def _job_payload(job: dict, include_result: bool = True) -> dict:
    out = {**job, "links": _links(job["analysis_id"])}
    if include_result and job["status"] == "completed":
        out["result"] = get_job_manager().result(job["analysis_id"])
    return out


def _require(aid: str, completed: bool = False) -> dict:
    if not aid.isalnum() or len(aid) > 64:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "analysis not found")
    job = get_job_manager().get(aid)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "analysis not found")
    if completed and job["status"] != "completed":
        code = status.HTTP_409_CONFLICT
        raise HTTPException(code, f"analysis is {job['status']}" + (f": {job['error']['message']}" if job.get("error") else ""))
    return job


@router.post("/analyze", status_code=status.HTTP_202_ACCEPTED, response_model=AnalysisJob,
             responses={200: {"description": "completed synchronously (wait=true)"}, 413: {}, 415: {}, 422: {}})
async def analyze(
    request: Request,
    file: UploadFile = File(..., description="Video of someone writing (mp4, mov, webm, avi, mkv, m4v)"),
    visible_pen_end: str = Form("upper"),
    lexicon: str = Form("", description="Optional comma/space-separated word list"),
    force_recognition_diagnostics: bool = Form(False),
    max_process_width: int | None = Form(None),
    frame_step: int | None = Form(None),
    wait: bool = Query(False, description="Block until the analysis finishes (for scripts/tests)."),
):
    s = get_settings()
    name = Path(file.filename or "upload").name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            f"unsupported file type '{ext or '?'}'; allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    try:
        params = AnalysisParams(visible_pen_end=visible_pen_end,
                                lexicon=[w for w in lexicon.replace(",", " ").split() if w],
                                force_recognition_diagnostics=force_recognition_diagnostics,
                                max_process_width=max_process_width, frame_step=frame_step)
    except Exception as exc:  # pydantic ValidationError
        raise HTTPException(422, str(exc)) from exc

    # stream to disk with a hard size limit (never hold the video in memory)
    dest = s.upload_tmp_dir / f"{uuid.uuid4().hex}{ext}"
    limit = s.max_upload_mb * (1 << 20)
    size = 0
    try:
        with dest.open("wb") as fh:
            while chunk := await file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"file exceeds {s.max_upload_mb} MB")
                fh.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "uploaded file is empty")
    try:  # validate before queueing so the client gets an immediate, specific error
        md = probe_video(dest)
        if md.frame_count_reported == 0 and md.fps_reported == 0:
            raise VideoDecodeError("no video stream found")
    except VideoDecodeError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, f"invalid video: {exc}") from exc

    opts = AnalysisOptions(visible_pen_end=params.visible_pen_end, lexicon=params.lexicon,
                           force_recognition_diagnostics=params.force_recognition_diagnostics,
                           max_process_width=params.max_process_width, frame_step=params.frame_step)
    jm = get_job_manager()
    job = jm.create(dest, name, size, opts)
    if wait:
        jm.wait(job["analysis_id"])
        return JSONResponse(_job_payload(jm.get(job["analysis_id"])), status_code=status.HTTP_200_OK)
    return _job_payload(job, include_result=False)


@router.get("/analyze/{analysis_id}", response_model=AnalysisJob)
def get_analysis(analysis_id: str):
    return _job_payload(_require(analysis_id))


@router.delete("/analyze/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis(analysis_id: str):
    _require(analysis_id)
    try:
        get_job_manager().delete(analysis_id)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.get("/analyze/{analysis_id}/trajectory")
def get_trajectory(analysis_id: str, format: str = Query("json", pattern="^(json|csv)$")):
    _require(analysis_id, completed=True)
    d = get_settings().analyses_dir / analysis_id
    if format == "csv":
        return FileResponse(d / "trajectory.csv", media_type="text/csv", filename=f"trajectory_{analysis_id}.csv")
    return JSONResponse(json.loads((d / "trajectory.json").read_text()))


@router.get("/analyze/{analysis_id}/analytics")
def get_analytics(analysis_id: str):
    _require(analysis_id, completed=True)
    res = get_job_manager().result(analysis_id) or {}
    return {
        "analysis_id": analysis_id,
        "analytics": res.get("analytics"),
        "segmentation": res.get("segmentation"),
        "tracking_assessment": (res.get("tracking") or {}).get("assessment"),
        "pen_state": "unknown",
        "notes": [
            "Speeds/positions refer to the tracked pen point in camera-stabilised image pixels, not paper coordinates.",
            "Pauses are low-speed intervals; they are not assumed to be letter or word boundaries.",
        ],
    }


@router.get("/analyze/{analysis_id}/visualization", response_model=VisualizationList)
def list_visualizations(analysis_id: str):
    _require(analysis_id, completed=True)
    res = get_job_manager().result(analysis_id) or {}
    base = f"/api/analyze/{analysis_id}/visualization"
    arts = [ArtifactInfo(name=Path(p).name, kind="plot", url=f"{base}/{Path(p).name}",
                         description=ARTIFACT_DESCRIPTIONS.get(Path(p).name, k)) for k, p in res.get("artifacts", {}).items()]
    arts += [ArtifactInfo(name=Path(p).name, kind="frame", url=f"{base}/{Path(p).name}",
                          description="representative video frame (processing resolution)") for p in res.get("representative_frames", [])]
    return VisualizationList(analysis_id=analysis_id, artifacts=arts,
                             notice="Reconstructions visualise the tracked pen point's motion; they are not the written text.")


@router.get("/analyze/{analysis_id}/visualization/{name}")
def get_visualization(analysis_id: str, name: str):
    _require(analysis_id, completed=True)
    if Path(name).name != name or name.startswith("."):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "artifact not found")
    d = get_settings().analyses_dir / analysis_id
    for sub in ("plots", "frames"):
        p = d / sub / name
        if p.is_file():
            return FileResponse(p)
    raise HTTPException(status.HTTP_404_NOT_FOUND, "artifact not found")
