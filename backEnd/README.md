# Invisible Handwriting Recognition — backend

This backend recovers pen motion from video and, **only when the evidence supports it**, decodes that motion as
text. It never reads the visible ink or paper. The only recognition input is the tracked pen-tip trajectory.

* Research and method choices are in `RESEARCH.md`.
* Measurements on `testing/1.mp4` are in `EXPERIMENT_REPORT.md`.
* What works, what does not, and the model metrics are in `FINAL_REPORT.md`.

## Pipeline

```
video → decode (timestamps, VFR) → frame quality → camera-motion compensation (phase correlation)
      → pen detection (texture/skin/PCA; MediaPipe hand ROI prior optional) → tracklet linking & selection
      → Kalman + RTS smoothing (short gaps "predicted", long gaps "lost")
      → Savitzky–Golay kinematics → pause / movement / gap segmentation (pen_state = unknown)
      → features → BiLSTM-CTC → greedy / beam decode (+ separate lexicon ranking)
      → gated result: recognized | insufficient_evidence | not_applicable | not_available
```

| Module | Role |
|---|---|
| `app/core/video_processor.py` | `VideoReader`, `probe_video`; rejects missing, empty, corrupt and zero-frame files |
| `app/core/frame_extractor.py` | luma, sharpness and motion per frame; representative frames |
| `app/core/camera_motion.py` | background-band phase correlation with keyframes |
| `app/core/pen_detector.py` | pen candidates, free end, orientation, score |
| `app/core/pen_tracker.py` | tracklets, selection, Kalman/RTS, status per frame |
| `app/core/signal_processing.py` | SG kinematics, One-Euro, moving average, jitter |
| `app/core/stroke_segmentation.py` | noise-floor-aware hysteresis segmentation, candidate boundaries |
| `app/core/feature_extraction.py` | arc-length features, motion analytics |
| `app/core/recognition.py` | BiLSTM-CTC model and checkpoint loading (CPU/CUDA, OOM fallback) |
| `app/core/decoder.py` | greedy and prefix beam CTC decoding, exact CTC lexicon scoring, CER/WER |
| `app/core/visualization.py` | plots |
| `app/services/analysis_service.py` | the full pipeline and recognition gating |
| `app/services/job_manager.py` | background jobs, persisted status, cleanup |
| `app/datasets/` | UCI Character Trajectories loader, synthetic words, paired video dataset format |

## Setup (Windows, Python 3.12)

```powershell
cd backEnd
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

`ffprobe` (from ffmpeg) on `PATH` is optional; it adds audio and rotation metadata.

The MediaPipe hand model `models/hand_landmarker.task` is optional. Without it the hand prior is skipped. To get
it, download `hand_landmarker.task` from Google's MediaPipe model storage into `models/`.

### GPU (optional)

The CPU wheel works everywhere. For an NVIDIA GPU such as the RTX 3050 (4 GB):

1. Install a current NVIDIA driver.
2. Replace torch with a CUDA wheel from <https://pytorch.org/get-started/locally/> (choose pip and CUDA), for
   example `pip install torch --index-url https://download.pytorch.org/whl/cu128`.

The recogniser uses CUDA when `torch.cuda.is_available()` and `IHR_USE_CUDA=true`, and falls back to CPU on
CUDA out-of-memory. The model has ~0.62 M parameters, so 4 GB is ample. Video processing is CPU-only (OpenCV).

## Run

```powershell
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then start the frontend (`frontEnd/`, `npm run dev`). It calls `http://localhost:8000` by default; override this
with `VITE_API_BASE_URL` (see `frontEnd/.env.example`). Interactive API docs are at <http://127.0.0.1:8000/docs>.

## API

| Method & path | Purpose |
|---|---|
| `GET /api/health` | component status (OpenCV, ffprobe, MediaPipe, torch, recogniser), job counts, limits |
| `POST /api/analyze` | multipart upload. Returns `202` with the job, or `200` with the finished result when `?wait=true` |
| `GET /api/analyze/{id}` | job status, stage progress and, when completed, the full result |
| `DELETE /api/analyze/{id}` | delete an analysis (`409` while it is running) |
| `GET /api/analyze/{id}/trajectory?format=json\|csv` | per-frame trajectory |
| `GET /api/analyze/{id}/analytics` | motion analytics and segmentation |
| `GET /api/analyze/{id}/visualization` | list of plots and frames |
| `GET /api/analyze/{id}/visualization/{name}` | one plot or frame |

`POST /api/analyze` form fields:

* `file` (required).
* `visible_pen_end`: `upper` (default) or `tip`. Recognition is attempted only for `tip`.
* `lexicon`: comma- or space-separated words, ranked separately from the visual decode.
* `force_recognition_diagnostics`: returns raw model output under `diagnostic_model_output` with
  `is_prediction: false`. This is never a reading.
* `max_process_width`, `frame_step`.

Errors:

* `415`: unsupported extension.
* `413`: file too large.
* `422`: empty, corrupt or unreadable video.
* `404`: unknown id.
* `409`: result not ready.
* Failed jobs carry `error.code`: `invalid_video`, `out_of_memory` or `internal_error`.

Example:

```powershell
curl.exe -F "file=@..\testing\1.mp4" "http://127.0.0.1:8000/api/analyze?wait=true"
```

### Recognition statuses

| Status | Meaning |
|---|---|
| `not_available` | no trained checkpoint (`models/recognizer_bilstm_ctc.pt`) or PyTorch is missing |
| `not_applicable` | the writing tip was not tracked (`visible_pen_end=upper`), or tracking coverage < 80 % |
| `insufficient_evidence` | the model ran but its confidence was below the threshold; no text is given |
| `recognized` | text plus alternative candidates and confidence |

## Training and data

```powershell
# proxy benchmark: synthetic words built from UCI Character Trajectories (downloaded into datasets/external/)
.venv\Scripts\python scripts\train_recognizer.py --epochs 20 --train-words 4000
```

The script writes `models/recognizer_bilstm_ctc.pt` and `.json`. The JSON holds the training metadata and the
held-out metrics, which are *synthetic* and come from one writer and 20 letters.

To build real paired data, record videos in which the tip is visible, each with a transcript:

```powershell
.venv\Scripts\python scripts\dataset_add_sample.py path\to\clip.mp4 "hello world" --pen-end tip --view top_down --split train
.venv\Scripts\python scripts\evaluate_video_dataset.py --split test
```

The format is described in `app/datasets/video_dataset.py`. The evaluator reports CER/WER only when labelled
samples exist.

## Tests

```powershell
.venv\Scripts\python -m pytest -m "not slow"   # unit and API tests on synthetic videos
.venv\Scripts\python -m pytest -m slow         # end-to-end on testing/1.mp4
```

## Experiments

```powershell
.venv\Scripts\python experiments\exp1_video_inspection.py
.venv\Scripts\python experiments\exp2_3_pen_detection_eval.py
.venv\Scripts\python experiments\exp4_7_pipeline_on_test_video.py
.venv\Scripts\python experiments\exp5_signal_processing.py
```

Outputs go to `experiments/output/`. The test video is only read.
