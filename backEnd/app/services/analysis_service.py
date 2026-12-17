"""End-to-end analysis pipeline orchestration.

VIDEO → decode → camera-motion estimation → pen detection → tracking →
signal processing → segmentation → features → recognition (if applicable)
→ decoding → result + artifacts.

Every stage reports progress through a callback so the API can expose real
processing status. Recognition is *gated*: it only produces a prediction if
a trained model exists AND the recording provides the evidence the model was
trained on (a tracked pen tip with sufficient coverage). Otherwise the result
says precisely why no text is returned.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Settings, get_settings
from ..core import decoder as ctc
from ..core import visualization as viz
from ..core.camera_motion import CameraMotionEstimator
from ..core.feature_extraction import FEATURE_NAMES, motion_analytics, trajectory_features
from ..core.frame_extractor import FrameQualityMeter, representative_indices, save_frame
from ..core.pen_detector import HandRoiPrior, PenDetector
from ..core.pen_tracker import FrameObservation, PenTracker
from ..core.recognition import Recognizer
from ..core.signal_processing import jitter_px, savgol_kinematics
from ..core.stroke_segmentation import estimate_noise_floor_speed, segment
from ..core.trajectory import build_samples, write_csv, write_json
from ..core.video_processor import VideoDecodeError, VideoReader

log = logging.getLogger(__name__)

STAGES = [
    ("decode", "Video decoding", "Open container, read metadata, validate stream"),
    ("tracking", "Pen detection & camera motion", "Per-frame pen candidates, hand mask, background shift"),
    ("linking", "Trajectory tracking", "Tracklet linking, track selection, Kalman/RTS gap handling"),
    ("signal", "Signal processing", "Savitzky–Golay smoothing, velocity, acceleration, curvature"),
    ("segmentation", "Movement segmentation", "Pauses, velocity minima, tracking gaps"),
    ("recognition", "Recognition", "Applicability check, BiLSTM-CTC inference, decoding"),
    ("artifacts", "Visualisations", "Plots, reconstruction canvas, representative frames"),
]

ProgressFn = Callable[[str, float, str], None]  # (stage_id, overall_fraction 0..1, message)
HAND_PROBE_FRAMES = 30


@dataclass
class AnalysisOptions:
    visible_pen_end: str = "upper"  # "upper" | "tip"
    max_process_width: int | None = None
    frame_step: int | None = None
    lexicon: list[str] = field(default_factory=list)
    force_recognition_diagnostics: bool = False  # run the model even when not applicable (output flagged, not a prediction)


_recognizer: Recognizer | None = None


def get_recognizer(settings: Settings | None = None) -> Recognizer:
    global _recognizer
    s = settings or get_settings()
    if _recognizer is None:
        _recognizer = Recognizer(s.models_dir / s.recognizer_checkpoint, prefer_cuda=s.use_cuda)
    return _recognizer


def reset_recognizer() -> None:
    global _recognizer
    _recognizer = None


def _noop(stage: str, frac: float, msg: str) -> None:  # pragma: no cover
    pass


def run_analysis(video_path: Path, out_dir: Path, options: AnalysisOptions | None = None,
                 progress: ProgressFn = _noop, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    opt = options or AnalysisOptions()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(exist_ok=True)
    (out_dir / "frames").mkdir(exist_ok=True)
    timings: dict[str, float] = {}
    warnings: list[str] = []
    t_start = time.perf_counter()

    # ------------------------------------------------------------- decode
    progress("decode", 0.0, "opening video")
    t0 = time.perf_counter()
    reader = VideoReader(video_path, max_width=opt.max_process_width or s.max_process_width,
                         frame_step=opt.frame_step or s.frame_step, max_frames=s.max_frames)
    reader.open()  # raises VideoDecodeError
    md = reader.metadata
    assert md is not None
    if md.extra.get("rotation") not in (None, 0):
        warnings.append(f"Container declares a {md.extra['rotation']}° rotation; coordinates are in the stored (unrotated) frame.")
    timings["decode_open_s"] = time.perf_counter() - t0
    progress("decode", 0.03, f"{md.width}x{md.height} @ {md.fps_reported:.2f} fps, ~{md.frame_count_reported} frames")

    # -------------------------------------------------------- per-frame pass
    t0 = time.perf_counter()
    detector = PenDetector(smooth_std_max=s.pen_smooth_std_max, sat_max=s.pen_sat_max, val_min=s.pen_val_min,
                           min_length_frac=s.pen_min_length_frac, min_elongation=s.pen_min_elongation)
    cam = CameraMotionEstimator(band=s.camera_motion_band, min_response=s.camera_motion_min_response) if s.camera_motion_enabled else None
    hand_prior = None
    hand_model = s.models_dir / "hand_landmarker.task"
    if s.hand_landmarks_enabled and hand_model.is_file():
        try:
            hand_prior = HandRoiPrior(str(hand_model))
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"MediaPipe hand prior unavailable ({type(exc).__name__}); continuing without it.")
    quality = FrameQualityMeter()
    obs: list[FrameObservation] = []
    qual = []
    hand_prior_hits = 0
    hand_prior_disabled = False
    hand_prior_used = hand_prior is not None
    rep_targets = set(representative_indices(md.frame_count_reported or 1, 8))
    rep_frames: dict[int, np.ndarray] = {}
    last_frame = None
    expected = max(1, (md.frame_count_reported or 1) // reader.frame_step)
    try:
        for k, fr in enumerate(reader.frames()):
            q = quality.measure(fr.index, fr.timestamp_ms, fr.image)
            qual.append(q)
            shift = cam.update(fr.image) if cam else None
            roi = hand_prior(fr.image, fr.timestamp_ms) if hand_prior else None
            hand_prior_hits += roi is not None
            if hand_prior and k == HAND_PROBE_FRAMES - 1 and hand_prior_hits < 0.2 * HAND_PROBE_FRAMES:
                # Adaptive: MediaPipe costs ~50 ms/frame; on close-up / cropped hands it rarely fires
                # (3/300 frames on the test video), so stop paying for it.
                hand_prior.close()
                hand_prior = None
                hand_prior_disabled = True
                warnings.append(f"MediaPipe hand landmarks found a hand in {hand_prior_hits}/{HAND_PROBE_FRAMES} probe frames; "
                                "hand prior disabled (pen detection does not depend on it).")
            det = detector.detect(fr.image, roi_prior=roi)
            obs.append(FrameObservation(fr.index, fr.timestamp_ms,
                                        shift.dx if shift else 0.0, shift.dy if shift else 0.0,
                                        shift.reliable if shift else True, det.candidates, det.hand_detected))
            if fr.index in rep_targets:
                rep_frames[fr.index] = fr.image
            last_frame = fr.image
            if k % 10 == 0:
                progress("tracking", 0.03 + 0.67 * min(1.0, (k + 1) / expected), f"frame {fr.index + 1}/{md.frame_count_reported or '?'}")
    finally:
        reader.close()
        if hand_prior:
            hand_prior.close()
    timings["frame_pass_s"] = time.perf_counter() - t0
    if md.truncated:
        warnings.append("Video stream ended early or hit the frame limit; analysis covers the decoded part only.")
    if md.decode_errors:
        warnings.append(f"{md.decode_errors} frame(s) could not be decoded and were skipped.")

    pw, ph = md.process_width, md.process_height
    inv = 1.0 / md.scale

    # ------------------------------------------------------------ linking
    progress("linking", 0.72, "linking pen candidates into a track")
    t0 = time.perf_counter()
    tracker = PenTracker(float(np.hypot(pw, ph)), max_gap_frames=s.tracker_max_gap_frames, gate_frac=s.tracker_gate_frac)
    tr = tracker.run(obs, pw, ph)
    timings["tracking_s"] = time.perf_counter() - t0
    status = np.array([p.status for p in tr.points])
    counts = Counter(status.tolist())
    n = len(tr.points)

    # ------------------------------------------------------------- signal
    progress("signal", 0.80, "smoothing trajectory and computing kinematics")
    t_ms = np.array([p.timestamp_ms for p in tr.points])
    valid = status != "lost"
    xs = np.array([np.nan if p.x_stab is None else p.x_stab for p in tr.points])
    ys = np.array([np.nan if p.y_stab is None else p.y_stab for p in tr.points])
    kin = savgol_kinematics(t_ms, xs, ys, valid, s.smoothing_window_ms, s.smoothing_polyorder)

    # ------------------------------------------------------- segmentation
    progress("segmentation", 0.85, "segmenting movement and pauses")
    noise_speed = estimate_noise_floor_speed(xs, ys, t_ms, status == "detected")
    seg = segment(t_ms, kin.speed, kin.x, kin.y, valid, noise_speed, s.pause_min_duration_ms)
    samples = build_samples(tr, kin, inv, md.width, md.height)
    for sg in seg.segments:
        for i in range(sg.start_index, sg.end_index + 1):
            samples[i].segment_kind, samples[i].segment_id = sg.kind, sg.id
    analytics = motion_analytics(t_ms, kin.x * inv, kin.y * inv, kin.speed * inv, kin.direction_deg, kin.curvature / inv,
                                 valid, seg.segments, seg.speed_lo * inv)

    # ---------------------------------------------------- recording assessment
    jit = jitter_px(xs[status == "detected"], ys[status == "detected"]) * inv
    ext_x = (np.nanmax(xs) - np.nanmin(xs)) * inv if valid.any() else 0.0
    ext_y = (np.nanmax(ys) - np.nanmin(ys)) * inv if valid.any() else 0.0
    cam_dy = np.array([o.cam_dy for o in obs]) * inv
    cam_dx = np.array([o.cam_dx for o in obs]) * inv
    cam_rel = float(np.mean([o.cam_reliable for o in obs])) if obs else 0.0
    detected_frac = counts.get("detected", 0) / max(1, n)
    tracked_point = "pen_tip" if opt.visible_pen_end == "tip" else "pen_upper_end"
    assessment = {
        "tracked_point": tracked_point,
        "tracked_point_description": (
            "visible writing tip of the pen" if tracked_point == "pen_tip" else
            "visible upper (non-writing) end of the pen; the writing tip itself is not observed"),
        "frames_total": n,
        "frames_detected": counts.get("detected", 0),
        "frames_predicted": counts.get("predicted", 0),
        "frames_lost": counts.get("lost", 0),
        "detected_fraction": round(detected_frac, 4),
        "usable_fraction": round((counts.get("detected", 0) + counts.get("predicted", 0)) / max(1, n), 4),
        "outliers_rejected": tr.rejected_outliers,
        "median_confidence": round(float(np.median([p.confidence for p in tr.points])) if n else 0.0, 3),
        "hand_mask_fraction": round(float(np.mean([o.hand_detected for o in obs])) if obs else 0.0, 4),
        "mediapipe_hand_prior": None if not hand_prior_used else {
            "frames_with_hand": hand_prior_hits, "disabled_after_probe": hand_prior_disabled},
        "camera_shift_px_max_abs": round(float(np.max(np.abs(np.r_[cam_dx, cam_dy]))) if obs else 0.0, 2),
        "camera_shift_reliable_fraction": round(cam_rel, 4),
        "trajectory_extent_px": [round(float(ext_x), 1), round(float(ext_y), 1)],
        "jitter_px_median_second_difference": round(float(jit), 3) if np.isfinite(jit) else None,
        "noise_floor_speed_px_s": round(noise_speed * inv, 2),
        "median_sharpness": round(float(np.median([q.sharpness for q in qual])), 1) if qual else None,
        "pen_contact_observable": False,
        "pen_contact_note": "Pen-on-paper contact cannot be observed from this camera geometry; pen_state is 'unknown'.",
    }
    if tracked_point != "pen_tip":
        warnings.append("The writing tip is not tracked. Trajectories describe the pen's visible upper end, which "
                        "moves with the tip but also rotates about the grip; it is not the written path.")
    if detected_frac < 0.5:
        warnings.append(f"Pen detected in only {detected_frac:.0%} of frames — trajectory is fragmentary.")
    if assessment["camera_shift_px_max_abs"] > 5:
        warnings.append(f"Camera moved up to {assessment['camera_shift_px_max_abs']:.0f} px; coordinates were "
                        "stabilised against the background (assumes the camera rotated rather than translated).")

    # ---------------------------------------------------------- recognition
    progress("recognition", 0.88, "checking recognition applicability")
    recog = _recognition(s, opt, assessment, t_ms, kin, valid, warnings)

    # ----------------------------------------------------------- artifacts
    progress("artifacts", 0.92, "rendering plots")
    t0 = time.perf_counter()
    meta = {
        "video": md.to_dict(), "coordinate_note": "x,y = camera-stabilised original-resolution px (frame 0 reference)",
        "tracked_point": tracked_point,
    }
    write_csv(samples, out_dir / "trajectory.csv")
    write_json(samples, out_dir / "trajectory.json", meta)
    raw_x, raw_y = xs * inv, ys * inv
    sx, sy = kin.x * inv, kin.y * inv
    conf = np.array([p.confidence for p in tr.points])
    from types import SimpleNamespace
    kin_orig = SimpleNamespace(x=sx, y=sy, speed=kin.speed * inv, accel=kin.accel * inv)
    seg_orig = [SimpleNamespace(**{**sg.to_dict(), "x": None if sg.x is None else sg.x * inv,
                                   "y": None if sg.y is None else sg.y * inv}) for sg in seg.segments]
    label = f"{Path(video_path).name} — tracked point: {tracked_point}"
    artifacts = {
        "trajectory": viz.plot_trajectory(out_dir / "plots" / "trajectory_raw_vs_smoothed.png", raw_x, raw_y, sx, sy, status, label),
        "time_series": viz.plot_time_series(out_dir / "plots" / "time_series.png", t_ms, raw_x, raw_y, kin_orig, conf,
                                            seg_orig, cam_dx, cam_dy, label),
        "reconstruction": viz.plot_reconstruction(out_dir / "plots" / "reconstruction.png", sx, sy, valid, status, seg_orig,
                                                  seg.boundaries, "Reconstructed motion of the tracked pen point — NOT the written text"),
        "direction_rose": viz.plot_direction_rose(out_dir / "plots" / "direction_rose.png", analytics["direction_bins"]),
    }
    if last_frame is not None:
        artifacts["overlay"] = viz.overlay_track_on_frame(
            out_dir / "plots" / "track_overlay_last_frame.jpg", last_frame,
            [p.x if p.x is not None else np.nan for p in tr.points],
            [p.y if p.y is not None else np.nan for p in tr.points], status, title="tracked point path (image coords)")
    frames_out = []
    for idx, img in sorted(rep_frames.items()):
        frames_out.append(save_frame(img, out_dir / "frames" / f"frame_{idx:06d}.jpg").name)
    timings["artifacts_s"] = time.perf_counter() - t0
    timings["total_s"] = time.perf_counter() - t_start

    result = {
        "video": md.to_dict(),
        "tracking": {
            "status_counts": dict(counts),
            "tracklets_found": tr.n_tracklets,
            "selected_tracklets": tr.selected_tracklets,
            "coverage": round(tr.coverage, 4),
            "assessment": assessment,
        },
        "trajectory_summary": {
            "n_samples": n,
            "fields": list(samples[0].__dataclass_fields__) if samples else [],
            "duration_ms": analytics["total_duration_ms"],
            "path_length_px": analytics["path_length_px"],
            "extent_px": analytics["extent_px"],
        },
        "segmentation": {"segments": seg_orig_dicts(seg, inv),
                         "candidate_boundaries": [b.to_dict() for b in seg.boundaries],
                         "speed_threshold_low": round(seg.speed_lo * inv, 2), "speed_threshold_high": round(seg.speed_hi * inv, 2),
                         "noise_floor_speed": round(seg.noise_floor_speed * inv, 2), "pen_state": seg.pen_state},
        "analytics": analytics,
        "recognition": recog,
        "frame_quality": {
            "luma_mean": round(float(np.mean([q.luma_mean for q in qual])), 2) if qual else None,
            "sharpness_median": round(float(np.median([q.sharpness for q in qual])), 1) if qual else None,
            "sharpness_p10": round(float(np.percentile([q.sharpness for q in qual], 10)), 1) if qual else None,
            "motion_energy_mean": round(float(np.mean([q.motion_energy for q in qual])), 2) if qual else None,
        },
        "artifacts": {k: f"plots/{Path(v).name}" for k, v in artifacts.items()},
        "representative_frames": [f"frames/{f}" for f in frames_out],
        "processing": {
            "timings_s": {k: round(v, 3) for k, v in timings.items()},
            "ms_per_frame": round(1000 * timings["frame_pass_s"] / max(1, n), 2),
            "process_resolution": [pw, ph],
            "frame_step": reader.frame_step,
            "options": {"visible_pen_end": opt.visible_pen_end, "lexicon_size": len(opt.lexicon),
                        "force_recognition_diagnostics": opt.force_recognition_diagnostics},
        },
        "warnings": warnings,
    }
    (out_dir / "analytics.json").write_text(json.dumps({"analytics": analytics, "segmentation": result["segmentation"]}, indent=1))
    progress("artifacts", 1.0, "done")
    return result


def seg_orig_dicts(seg, inv: float) -> list[dict]:
    """Segments rescaled from processing to original-resolution pixels."""
    out = []
    for sg in seg.segments:
        d = sg.to_dict()
        d["path_length_px"] = round(d["path_length_px"] * inv, 2)
        d["mean_speed"] = round(d["mean_speed"] * inv, 2) if np.isfinite(d["mean_speed"]) else None
        d["x"] = None if d["x"] is None else round(d["x"] * inv, 2)
        d["y"] = None if d["y"] is None else round(d["y"] * inv, 2)
        out.append(d)
    return out


def _recognition(s: Settings, opt: AnalysisOptions, assessment: dict, t_ms, kin, valid, warnings: list[str]) -> dict:
    rec = get_recognizer(s)
    st = rec.status()
    out: dict = {
        "status": None, "reason": None, "predicted_text": None, "confidence": None, "candidates": [],
        "lexicon_candidates": [], "model": {"state": st.state, "detail": st.detail, "device": st.device,
                                             "device_info": st.device_info, "checkpoint": st.checkpoint,
                                             "training": st.meta.get("training") if st.meta else None},
        "evidence_basis": "pen-trajectory only (no pixels of the paper or ink are used)",
        "diagnostic_model_output": None,
    }
    reasons = []
    if st.state != "ready":
        reasons.append(f"No usable recognition model ({st.detail}).")
    if assessment["tracked_point"] != "pen_tip":
        reasons.append("The pen's writing tip is not observed in this recording; the tracked point (the pen's upper end) "
                       "does not trace the written path, so its motion cannot be decoded as handwriting.")
    if assessment["usable_fraction"] < s.min_tracking_coverage_for_recognition:
        reasons.append(f"Tracking covers only {assessment['usable_fraction']:.0%} of frames "
                       f"(< {s.min_tracking_coverage_for_recognition:.0%} required).")
    applicable = not reasons

    def infer() -> dict:
        m = valid & np.isfinite(kin.x)
        feats = trajectory_features(kin.x[m], kin.y[m], t_ms[m] / 1000.0, pen=None, step=rec.meta.get("arc_step", 0.05))
        lp = rec.log_probs(feats)
        beams = ctc.beam_search(lp, rec.charset, beam=16, top_k=5)
        g_text, g_conf = ctc.greedy(lp, rec.charset)
        lex = ctc.lexicon_scores(lp, rec.charset, [w.lower() for w in opt.lexicon], top_k=5) if opt.lexicon else []
        return {"features": {"names": FEATURE_NAMES, "n_steps": int(feats.shape[0])},
                "greedy": {"text": g_text, "mean_char_posterior": round(g_conf, 4)},
                "beam": [{"text": b.text, "log_prob": round(b.log_prob, 3), "share": round(b.confidence, 4)} for b in beams],
                "lexicon": [{"text": b.text, "log_prob": round(b.log_prob, 3), "share": round(b.confidence, 4)} for b in lex]}

    if applicable:
        r = infer()
        top = r["beam"][0] if r["beam"] else None
        conf = float(min(r["greedy"]["mean_char_posterior"], top["share"])) if top else 0.0
        out["candidates"] = r["beam"]
        out["lexicon_candidates"] = r["lexicon"]
        out["confidence"] = round(conf, 4)
        if top and conf >= s.min_recognition_confidence:
            out["status"] = "recognized"
            out["predicted_text"] = top["text"]
        else:
            out["status"] = "insufficient_evidence"
            out["reason"] = f"Model confidence {conf:.2f} is below the reporting threshold {s.min_recognition_confidence:.2f}."
        domain = (st.meta.get("training") or {}).get("domain_note")
        if domain:
            warnings.append(f"Recognition model domain: {domain}")
    else:
        out["status"] = "not_available" if st.state != "ready" else "not_applicable"
        out["reason"] = " ".join(reasons)
        if opt.force_recognition_diagnostics and st.state == "ready" and valid.sum() > 5:
            r = infer()
            out["diagnostic_model_output"] = {
                "is_prediction": False,
                "notice": "Model run on a trajectory it was not designed for (see reason). This output is NOT a reading "
                          "of the handwriting and must not be presented as one.",
                **r,
            }
    return out


__all__ = ["run_analysis", "AnalysisOptions", "STAGES", "VideoDecodeError", "get_recognizer", "reset_recognizer"]
