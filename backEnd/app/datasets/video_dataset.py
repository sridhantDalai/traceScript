"""Paired video ↔ trajectory ↔ transcription dataset (for future supervised training).

Layout (``datasets/video_pairs/`` by default)::

    manifest.jsonl                 one JSON object per sample (schema below)
    samples/<sample_id>/video.<ext>        (optional copy of the original video)
    samples/<sample_id>/trajectory.json    pipeline output (same format as the API)
    samples/<sample_id>/result.json        full analysis result (tracking quality etc.)

Manifest record::

    {
      "sample_id": "s_20261217_0001",
      "transcription": "hello world",          # ground truth, typed by the person who wrote it
      "language": "en",
      "writing_style": "cursive" | "print" | "mixed",
      "split": "train" | "val" | "test",       # assign by WRITER to avoid leakage
      "writer_id": "w01",
      "recording": {"camera_view": "top_down" | "side" | "oblique", "visible_pen_end": "tip" | "upper",
                    "device": "...", "fps": 30.0, "resolution": [1920, 1080], "pen_type": "ballpoint",
                    "lighting": "...", "notes": "..."},
      "tracking": {"usable_fraction": 0.97, "tracked_point": "pen_tip", ...},
      "created_at": "ISO-8601"
    }

Only samples with ``tracked_point == "pen_tip"`` and good coverage are used for
training a recogniser whose input is a pen-tip trajectory.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..core.feature_extraction import trajectory_features

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "datasets" / "video_pairs"
REQUIRED = ("sample_id", "transcription", "language", "split", "recording")


@dataclass
class PairedSample:
    record: dict
    trajectory_path: Path

    def features(self, arc_step: float = 0.05, min_conf: float = 0.0):
        d = json.loads(self.trajectory_path.read_text())["samples"]
        keep = [s for s in d if s["x_smooth"] is not None and s["confidence"] >= min_conf]
        if len(keep) < 5:
            return None
        x = np.array([s["x_smooth"] for s in keep]); y = np.array([s["y_smooth"] for s in keep])
        t = np.array([s["timestamp_ms"] for s in keep]) / 1000.0
        return trajectory_features(x, y, t, pen=None, step=arc_step)


def validate_record(rec: dict) -> list[str]:
    errs = [f"missing '{k}'" for k in REQUIRED if k not in rec]
    if rec.get("split") not in (None, "train", "val", "test"):
        errs.append("split must be train/val/test")
    if not str(rec.get("transcription", "")).strip():
        errs.append("empty transcription")
    return errs


def add_sample(video: Path, transcription: str, *, root: Path = DEFAULT_ROOT, language: str = "en",
               writing_style: str = "unknown", split: str = "train", writer_id: str = "unknown",
               recording: dict | None = None, copy_video: bool = True, visible_pen_end: str = "tip") -> dict:
    """Run the analysis pipeline on ``video`` and register it with its label."""
    from ..services.analysis_service import AnalysisOptions, run_analysis

    root = Path(root)
    sid = "s_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    d = root / "samples" / sid
    d.mkdir(parents=True, exist_ok=True)
    res = run_analysis(Path(video), d, AnalysisOptions(visible_pen_end=visible_pen_end))
    (d / "result.json").write_text(json.dumps(res))
    for sub in ("plots", "frames"):
        shutil.rmtree(d / sub, ignore_errors=True)  # keep the dataset lean
    if copy_video:
        shutil.copy2(video, d / f"video{Path(video).suffix.lower()}")
    a = res["tracking"]["assessment"]
    rec = {
        "sample_id": sid, "transcription": transcription.strip(), "language": language, "writing_style": writing_style,
        "split": split, "writer_id": writer_id,
        "recording": {"visible_pen_end": visible_pen_end, "fps": res["video"]["fps_measured"],
                      "resolution": [res["video"]["width"], res["video"]["height"]], **(recording or {})},
        "tracking": {k: a[k] for k in ("tracked_point", "usable_fraction", "detected_fraction", "median_confidence")},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    errs = validate_record(rec)
    if errs:
        raise ValueError("; ".join(errs))
    root.mkdir(parents=True, exist_ok=True)
    with (root / "manifest.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load(root: Path = DEFAULT_ROOT, *, split: str | None = None, require_tip: bool = True,
         min_usable_fraction: float = 0.8) -> list[PairedSample]:
    mf = Path(root) / "manifest.jsonl"
    if not mf.is_file():
        return []
    out = []
    for line in mf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if validate_record(rec) or (split and rec["split"] != split):
            continue
        tr = rec.get("tracking", {})
        if require_tip and tr.get("tracked_point") != "pen_tip":
            continue
        if tr.get("usable_fraction", 0) < min_usable_fraction:
            continue
        p = Path(root) / "samples" / rec["sample_id"] / "trajectory.json"
        if p.is_file():
            out.append(PairedSample(rec, p))
    return out
