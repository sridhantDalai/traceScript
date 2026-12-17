# Final report — Invisible Handwriting Recognition backend

The measured details are in `EXPERIMENT_REPORT.md`, and the method choices and sources in `RESEARCH.md`. Every
number below was measured in this repository on the stated data.

## 1. Bottom line

* **The test video cannot be read as handwriting.** The writing tip and the paper are never in view. The camera is
  at table height looking across the desk, so only the transparent pen's upper end, the fist and the forearm are
  visible. The backend tracks the pen's upper end reliably, but that point does not trace the written path. On this
  video it correctly returns `not_applicable`, with no text.
* **The pipeline is complete and working**:
  * upload and validation, decoding and camera stabilisation;
  * pen detection and tracking, with explicit `detected`/`predicted`/`lost` per frame;
  * smoothing, kinematics, segmentation, analytics and plots;
  * a trained BiLSTM-CTC recogniser and decoding;
  * an evidence gate, jobs and the API, and the connected frontend.
* **A model was trained**, on synthetic words built from a public single-writer pen-tip dataset. Its accuracy on that
  synthetic benchmark is reported below. **Its accuracy on camera-derived trajectories is unknown**: no labelled
  video exists to measure it.

## 2. What worked

| Component | Evidence |
|---|---|
| Pen (upper-end) tracking on the test video | estimate in 300/300 frames (296 detected, 4 bridged, 0 lost). Against 16 hand-annotated frames: median error 6.83 px, max 14.78 px, 0 frames off by > 25 px |
| Camera-motion compensation | up to 24.6 px of drift removed; phase correlation agrees with ECC to ~0.1 px |
| Smoothing | Savitzky–Golay 230 ms: median error vs GT 4.86 px, jitter reduced from 5.66 to 2.10 px. All filters tested are within annotation uncertainty of each other |
| Segmentation / analytics | 10 movement and 10 pause segments, 32 candidate boundaries, 5 direction changes ≥ 45° |
| Synthetic-video detection test | median 1.25 px error; no false detections while the pen is hidden |
| Recognition gating | with the trained model present, the test video gives `not_applicable`, or `insufficient_evidence` (confidence 0.33) when the caller claims the tip is visible |
| API and frontend | upload → live stage progress → results → analytics verified in the browser against the running server; the required "Trajectory extracted successfully. Handwriting recognition is not yet available for this recording." message is shown |
| Tests | 48 passed: video I/O including empty, corrupted and invalid files; detection; occlusion; tracking; filtering; segmentation; analytics; decoding; missing, corrupt and late-appearing checkpoints; API status codes; gating; end-to-end on `testing/1.mp4` |

## 3. What did not work, or is not possible here

* **Recognising text from `testing/1.mp4`.** The tip is not observed, and the tracked point's motion is dominated
  by wrist and finger rotation. Its median speed (47.8 px/s) is close to the measured noise floor (43.8 px/s).
* **Pen-up/pen-down detection.** The contact point is not visible, and the audio has no usable writing sound.
  `pen_state` is always `unknown`.
* **MediaPipe Hand Landmarker** found the side-on fist in 3/300 frames. It is used only as an optional region prior,
  which is switched off automatically when it rarely fires. It is never used as a pen-tip estimate.
* **Colour thresholding and Lucas–Kanade flow** failed on the transparent pen (median errors 294.7 px and 18.2 px).
* **Out-of-domain behaviour of the model.** When forced to run on the test video's upper-end trajectory (diagnostic
  mode), it emitted `ssssvqrss` with a mean per-character posterior of 0.82. A softmax posterior is not a reliable
  out-of-domain detector. This is why the gate checks *what was tracked* and *tracking coverage* before it looks at
  model confidence, and why diagnostic output is labelled `is_prediction: false` and never shown as a reading.

## 4. Was a model trained? On what data?

Yes. `models/recognizer_bilstm_ctc.pt` (with metadata in `.json`):

* **Architecture:** conv front-end (stride 2) + 2-layer BiLSTM (hidden 128) + CTC; 622,421 parameters.
* **Input features:** arc-length-resampled dx, dy, cos/sin direction, turning angle, pen state, log speed.
* **Data:** UCI *Character Trajectories* (Williams, Toussaint & Storkey): 2858 tablet pen-tip samples of
  **20 lowercase letters from one writer**. Samples were split 70/15/15 by character (1989/418/451).
* **Training words:** synthesised from training-split letters with pen-up joins, random slant, rotation and scale,
  30 Hz resampling, position noise σ ∈ [0, 0.08] x-height, and pen state hidden in 60 % of examples.
  4000 fresh words per epoch, 20 epochs.
* **Hardware:** CPU only (no CUDA device was available), 1876 s.
* Validation CER (greedy) fell from 1.00 to about 0.02. The best checkpoint (epoch 11, val CER 0.018) was kept.

### Metrics (held-out character samples; synthetic words; 30 Hz)

| Test set | n | CER | Word accuracy | WER |
|---|---|---|---|---|
| Random 2–7-letter strings, noise 0.03, greedy | 600 | 0.0154 | 0.933 | 0.067 |
| Random strings, beam search | 600 | 0.0154 | 0.933 | 0.067 |
| Real words from the 20-letter alphabet, noise 0.03, greedy | 202 | 0.0107 | 0.960 | 0.040 |
| Real words, beam search | 202 | 0.0093 | 0.965 | 0.035 |
| Real words, lexicon (101 words) top-1 | 202 | — | 0.995 | — |

Noise sweep: random strings, greedy decoding, n = 300 each, noise σ as a fraction of letter height.

| σ | 0 | 0.03 | 0.06 | 0.10 | 0.15 | 0.25 |
|---|---|---|---|---|---|---|
| CER | 0.008 | 0.025 | 0.033 | 0.109 | 0.336 | 0.752 |
| word accuracy | 0.963 | 0.897 | 0.863 | 0.617 | 0.220 | 0.007 |

**How to read these numbers.**

* They measure the recogniser on clean, one-writer, tablet-quality tip trajectories downsampled to 30 Hz. The
  writer, alphabet and synthetic joins are shared between train and test; only the individual character samples
  are held out.
* They are **not** handwriting-recognition accuracy in general, and **not** accuracy on video. The sweep shows
  accuracy collapsing once positional noise exceeds ~10 % of letter height.
* For scale, the test video's upper-end trajectory has a jitter of ~5.7 px over an ~80 × 70 px extent. Even if this
  were a tip trajectory, it would sit at the high-noise end of the sweep.
* No CER or WER is reported for video, because no labelled video exists.

## 5. Tracking accuracy (test video)

This is measured on the pen's **upper end** (the tracked point), against my own annotation of 16 frames
(±~4 px uncertainty):

* median 6.83 px;
* mean 6.85 px;
* max 14.78 px;
* 0/16 frames off by more than 25 px.

The frame size is 848 × 478. Sixteen frames from one clip is a small sample, so these values do not establish
accuracy on other recordings.

## 6. What is needed to get real recognition

1. **Recordings in which the writing tip is visible.** A top-down or steep camera over the writing area, fixed on a
   tripod, at ≥ 30 fps (60 fps preferred), in bright light. Choose `visible_pen_end=tip` at upload.
2. **Labels.** A transcript for every clip, added with `scripts/dataset_add_sample.py` (format in
   `app/datasets/video_dataset.py`). Use several writers and keep separate writers in the test split.
3. **Contact information**, if possible: a low side view of the tip, a contact microphone or a pressure pen, to
   replace `pen_state = unknown`.
4. **Fine-tuning** the synthetic-pretrained model on those pairs. Then evaluate with
   `scripts/evaluate_video_dataset.py`, which reports CER/WER only when labelled samples exist.
5. **Wider pretraining data** (all letters, many writers), e.g. IAM-OnDB, which requires registration.
6. **Calibrated confidence**, for example temperature scaling or an out-of-distribution score, validated on held-out
   *video* data. The 0.5 threshold is a conservative default, not a calibrated value.

## 7. Engineering notes

* **Hardware:** the machine runs CPU-only PyTorch (only an Intel GPU is visible, with no NVIDIA driver or CUDA).
  The code uses CUDA when present and falls back to CPU, including on out-of-memory. Analysis takes ~36 s for the
  9.9 s test clip (~106 ms/frame at 848 × 478); per-frame pen detection dominates.
* **Training speed:** packed LSTM sequences were 6–13× slower on this CPU build. The model therefore uses unpacked
  length-bucketed batches with a stride-2 front-end.
* **Integration fix:** in React StrictMode (dev) the progress view's "cancelled" flag stayed set after the
  simulated remount, so polling never started. It is now reset on mount.
* **Late checkpoints:** a running server picks up a checkpoint that appears or changes later (covered by a test).
* **CORS:** any `localhost`/`127.0.0.1` port is allowed, since Vite may move ports.
* **Frontend changes:**
  * the mock prediction, simulation and sample-generator modules were moved out of `src/` to
    `frontEnd/_legacy_mock_frontend/` (kept, not deleted);
  * the "Simulated" labels were replaced;
  * the analysis, results and analytics views now use the backend.
* **The test video** `testing/1.mp4` was only read, never modified (sha256 `47e02039…afc0b`).
