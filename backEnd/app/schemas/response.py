from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

JobState = Literal["queued", "processing", "completed", "failed"]
StageState = Literal["pending", "running", "completed", "failed", "skipped"]


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class StageStatus(BaseModel):
    id: str
    title: str
    detail: str
    status: StageState = "pending"
    started_at: float | None = None
    finished_at: float | None = None


class ErrorInfo(BaseModel):
    code: str
    message: str


class Links(BaseModel):
    self: str
    trajectory_json: str
    trajectory_csv: str
    analytics: str
    visualization: str


class VideoMetadataModel(_Open):
    width: int
    height: int
    fps_reported: float
    frame_count_reported: int
    frames_decoded: int
    duration_s_measured: float
    fps_measured: float
    variable_frame_rate: bool
    codec: str
    has_audio: bool | None = None


class RecognitionCandidate(BaseModel):
    text: str
    log_prob: float
    share: float = Field(description="Posterior share among the returned beams (not a calibrated probability).")


class RecognitionResult(_Open):
    status: Literal["recognized", "insufficient_evidence", "not_applicable", "not_available"]
    reason: str | None = None
    predicted_text: str | None = None
    confidence: float | None = None
    candidates: list[RecognitionCandidate] = []
    lexicon_candidates: list[RecognitionCandidate] = []
    evidence_basis: str
    model: dict[str, Any]
    diagnostic_model_output: dict[str, Any] | None = None


class AnalysisResult(_Open):
    video: VideoMetadataModel
    tracking: dict[str, Any]
    trajectory_summary: dict[str, Any]
    segmentation: dict[str, Any]
    analytics: dict[str, Any]
    recognition: RecognitionResult
    frame_quality: dict[str, Any]
    artifacts: dict[str, str]
    representative_frames: list[str]
    processing: dict[str, Any]
    warnings: list[str]


class AnalysisJob(BaseModel):
    analysis_id: str
    status: JobState
    progress: float = Field(0.0, ge=0.0, le=1.0)
    current_stage: str | None = None
    message: str | None = None
    stages: list[StageStatus]
    file_name: str
    file_size_bytes: int
    created_at: float
    updated_at: float
    error: ErrorInfo | None = None
    links: Links
    result: AnalysisResult | None = None


class ArtifactInfo(BaseModel):
    name: str
    kind: Literal["plot", "frame", "data"]
    url: str
    description: str


class VisualizationList(BaseModel):
    analysis_id: str
    artifacts: list[ArtifactInfo]
    notice: str


class ComponentStatus(_Open):
    available: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    components: dict[str, ComponentStatus]
    jobs: dict[str, int]
    limits: dict[str, Any]
