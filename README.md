# TraceScript — Invisible Handwriting Recognition

TraceScript recovers 2D pen motion from video, analyzes kinematics and stroke pauses, and decodes the trajectory into text **only when the writing tip is observed and confidence supports it**. It never reads visible ink or paper pixels—the sole recognition input is the tracked pen-tip trajectory.

---

## Key Features

- **Camera-Motion Compensation** — Background-band phase correlation removes handheld camera drift before trajectory analysis.
- **Texture-Based Pen Detection & Tracking** — Detects low-texture/smooth pen barrels via local standard deviation, HSV filtering, skin masking, PCA orientation, and an optional MediaPipe Hand Landmarker ROI prior, followed by tracklet linking and Kalman/RTS smoothing with explicit `detected`, `predicted`, and `lost` per-frame states.
- **Signal Processing & Segmentation** — Gap-aware Savitzky–Golay smoothing and differentiation, noise-floor-aware pause/movement hysteresis segmentation, and candidate velocity-minimum boundary detection.
- **Trajectory-Only BiLSTM-CTC Recognizer** — Conv front-end + 2-layer BiLSTM + CTC decoder (`622,421` parameters) over arc-length-resampled features (`dx`, `dy`, `cos_dir`, `sin_dir`, `turn`, `pen`, `log_speed`) with greedy decoding, prefix beam search, and separate lexicon ranking.
- **Strict Evidence Gating** — Refuses to hallucinate text when the writing tip is not visible (`not_applicable`), tracking coverage is below threshold (`< 80%`), or model confidence is too low (`insufficient_evidence`).
- **Interactive Web UI** — 4-stage React + TypeScript workspace (`Capture & Preview` via video upload or live webcam -> `Analysis` live job progress -> `Results` gated prediction & exportable artifacts -> `Motion Analytics` animated trajectory replay).

---

## Repository Structure

```text
traceScript/
├── backEnd/
│   ├── app/
│   │   ├── api/                 # FastAPI endpoints (/api/health, /api/analyze, artifacts)
│   │   ├── core/                # Video I/O, camera motion, pen detector/tracker, SG filter, BiLSTM-CTC
│   │   ├── datasets/            # UCI Character Trajectories loader, synthetic words, video dataset spec
│   │   ├── schemas/             # Pydantic request & response schemas
│   │   ├── services/            # End-to-end analysis pipeline, evidence gate, background job manager
│   │   ├── config.py            # Environment-driven settings (IHR_* prefix)
│   │   └── main.py              # FastAPI app entrypoint
│   ├── datasets/external/       # UCI Character Trajectories dataset (proxy benchmark)
│   ├── experiments/             # Measurement scripts, manual annotations, and output plots
│   ├── models/                  # Trained BiLSTM-CTC checkpoint (.pt/.json) & MediaPipe hand model
│   ├── scripts/                 # Training & paired-video dataset CLI scripts
│   ├── tests/                   # Unit, API, and end-to-end pytest suite
│   ├── EXPERIMENT_REPORT.md     # Detailed measurements on testing/1.mp4
│   ├── FINAL_REPORT.md          # System capabilities, metrics, and limitations
│   ├── RESEARCH.md              # Literature framing and method selection notes
│   └── requirements.txt
├── frontEnd/
│   ├── src/
│   │   ├── api/                 # Typed API client for FastAPI backend
│   │   ├── components/          # Capture, webcam, progress, results, and motion analytics views
│   │   ├── types/               # TypeScript contracts mirroring backend schemas
│   │   └── utils/               # Formatting helpers
│   ├── ai/DESIGN.md             # UI design tokens and visual reference
│   ├── _legacy_mock_frontend/   # Archived pre-integration mock components
│   └── package.json
└── testing/
    └── 1.mp4                    # Read-only reference clip (side-on view, upper pen end visible)
```

---

## Pipeline Overview

```text
video (.mp4, .mov, .webm, .avi, .mkv, .m4v)
  -> decode frames & timestamps (VFR-aware) + frame quality metrics
  -> background-band phase correlation (camera drift compensation)
  -> pen candidate detection (smooth barrel texture / skin / PCA + optional hand ROI prior)
  -> tracklet linking + Kalman filter & RTS smoother (detected / predicted / lost)
  -> Savitzky-Golay kinematics + pause / movement / gap segmentation
  -> arc-length-resampled features -> BiLSTM-CTC -> greedy / prefix beam (+ separate lexicon)
  -> evidence gate -> recognized | insufficient_evidence | not_applicable | not_available
```

---

## Sample Output (`testing/1.mp4`)

On the included `testing/1.mp4` clip (`848 x 478`, `300` frames at `30.43 fps`), the camera sits at table height looking across the desk, so only the **upper end** of a transparent pen is visible above the fist:

- Tracks **300 / 300** frames (`296` detected, `4` Kalman-bridged, `0` lost) while compensating up to `~25 px` of handheld camera drift.
- Achieves **6.83 px** median error (`14.78 px` max) against 16 hand-annotated reference frames.
- Correctly outputs `recognition.status = "not_applicable"` with no fabricated transcript, because the writing tip and paper are out of view.

| Tracked Overlay (Image Coords) | Reconstructed Motion Path |
|---|---|
| ![Tracked path overlay](backEnd/experiments/output/pipeline_test_video/plots/track_overlay_last_frame.jpg) | ![Reconstructed motion path](backEnd/experiments/output/pipeline_test_video/plots/reconstruction.png) |

![Kinematics and camera shift time series](backEnd/experiments/output/pipeline_test_video/plots/time_series.png)

---

## Getting Started

### Prerequisites

- **Python 3.12**
- **Node.js** & **npm**
- Optional: `ffprobe` (from FFmpeg) on `PATH` for audio stream and rotation metadata
- Optional: CUDA-capable GPU with a CUDA PyTorch wheel and `IHR_USE_CUDA=true` (falls back to CPU automatically)

### 1. Backend Setup & Run

```powershell
cd backEnd
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Copy `backEnd/.env.example` to `backEnd/.env` to customize settings (`IHR_` prefix).
- Interactive API docs (Swagger UI) are served at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup & Run

```powershell
cd frontEnd
npm install
npm run dev
```

- Runs on `http://localhost:5173` and connects to `http://localhost:8000` by default (override via `VITE_API_BASE_URL` in `frontEnd/.env`; see `frontEnd/.env.example`).

---

## API Endpoints

| Method & Path | Description |
|---|---|
| `GET /api/health` | Component health (`opencv`, `ffprobe`, `mediapipe`, `torch`, `recognizer`), active jobs, and limits |
| `POST /api/analyze` | Upload a video (`file`, `visible_pen_end=upper\|tip`, `lexicon`, `force_recognition_diagnostics`, `max_process_width`, `frame_step`); returns `202` job or `200` with `?wait=true` |
| `GET /api/analyze/{id}` | Job status, per-stage progress, and full result when completed |
| `DELETE /api/analyze/{id}` | Delete an analysis (`409` while running) |
| `GET /api/analyze/{id}/trajectory?format=json\|csv` | Per-frame raw, stabilized, smoothed, and kinematic trajectory samples |
| `GET /api/analyze/{id}/analytics` | Motion analytics and pause/movement segmentation |
| `GET /api/analyze/{id}/visualization` | List generated plots and extracted key frames |
| `GET /api/analyze/{id}/visualization/{name}` | Download a specific plot or frame image |

### Recognition Gating Statuses

| Status | Meaning |
|---|---|
| `recognized` | Writing tip was tracked with sufficient coverage and confidence; returns decoded text and top candidates |
| `insufficient_evidence` | Model ran on tip trajectory, but confidence fell below `IHR_MIN_RECOGNITION_CONFIDENCE` (`0.5` default) |
| `not_applicable` | Tracked point was not the writing tip (`visible_pen_end=upper`), or tracking coverage was `< 80%` |
| `not_available` | PyTorch is unavailable or no trained checkpoint exists in `backEnd/models/` |

---

## Recognition Model & Benchmarks

The included checkpoint (`backEnd/models/recognizer_bilstm_ctc.pt`) is trained on synthetic words composed from the [UCI Character Trajectories](https://archive.ics.uci.edu/dataset/175/character+trajectories) dataset (`2,858` tablet pen-tip samples across `20` lowercase letters from a single writer, stratified 70/15/15 by character instance, resampled to `30 Hz` with hidden pen-up/pen-down state in 60% of samples and positional jitter).

| Held-Out Synthetic Test Set (`noise = 0.03`, `30 Hz`) | Samples | CER | Word Accuracy |
|---|---|---|---|
| Random 2–7-letter strings (greedy & beam) | 600 | 0.0154 | 93.3% |
| Real words from 20-letter alphabet (greedy) | 202 | 0.0107 | 96.0% |
| Real words from 20-letter alphabet (beam) | 202 | 0.0093 | 96.5% |
| Real words with 101-word lexicon (top-1) | 202 | — | 99.5% |

> **Important scope note:** These figures evaluate synthetic words built from clean single-writer tablet trajectories (`20` lowercase letters). No labeled handwriting video dataset exists in this repository yet, so real camera-derived CER/WER has not been measured.

### Training & Paired Video Dataset Scripts

```powershell
cd backEnd

# Retrain BiLSTM-CTC on synthetic words from UCI Character Trajectories
.venv\Scripts\python scripts\train_recognizer.py --epochs 20 --train-words 4000

# Build and evaluate a real paired video dataset (with visible writing tip)
.venv\Scripts\python scripts\dataset_add_sample.py path\to\clip.mp4 "hello world" --pen-end tip --view top_down --split train
.venv\Scripts\python scripts\evaluate_video_dataset.py --split test
```

For real handwriting recognition from video, record with a **top-down or steep camera view where the writing tip is visible** (`visible_pen_end=tip`), tripod-stabilized at `>= 30 fps` (ideally `60 fps`), in bright lighting.

---

## Testing & Experiments

```powershell
cd backEnd

# Fast unit & API tests (synthetic video fixtures)
.venv\Scripts\python -m pytest -m "not slow"

# End-to-end integration test on testing/1.mp4 (~35 s on CPU)
.venv\Scripts\python -m pytest -m slow
```

Reproduce the measurement scripts (outputs saved to `backEnd/experiments/output/`):

```powershell
cd backEnd
.venv\Scripts\python experiments\exp1_video_inspection.py
.venv\Scripts\python experiments\exp2_3_pen_detection_eval.py
.venv\Scripts\python experiments\exp4_7_pipeline_on_test_video.py
.venv\Scripts\python experiments\exp5_signal_processing.py
```

---

## Documentation

- [Backend Architecture & API Guide](backEnd/README.md)
- [Research Notes & Method Selection](backEnd/RESEARCH.md)
- [Experiment Report (`testing/1.mp4`)](backEnd/EXPERIMENT_REPORT.md)
- [Final Engineering Report](backEnd/FINAL_REPORT.md)
- [Frontend Design Reference](frontEnd/ai/DESIGN.md)
