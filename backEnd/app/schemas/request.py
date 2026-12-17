from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}


class AnalysisParams(BaseModel):
    """Options accepted (as multipart form fields) by ``POST /api/analyze``."""

    visible_pen_end: Literal["upper", "tip"] = Field(
        "upper", description="Which end of the pen protrudes visibly from the hand: 'upper' (non-writing end, "
                             "camera beside/behind the hand) or 'tip' (camera sees the writing tip). Recognition "
                             "is only attempted for 'tip'.")
    lexicon: list[str] = Field(default_factory=list, max_length=5000,
                               description="Optional word list; ranked separately from the visual-only decode.")
    force_recognition_diagnostics: bool = Field(
        False, description="Run the model even when recognition is not applicable. Output is returned under "
                           "'diagnostic_model_output' with is_prediction=false and is never a reading.")
    max_process_width: int | None = Field(None, ge=160, le=3840)
    frame_step: int | None = Field(None, ge=1, le=10)

    @field_validator("lexicon")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return [w.strip().lower() for w in v if w and w.strip()][:5000]
