# Experiment report — `testing/1.mp4`

All experiments ran on the original test video, read-only (the file was never modified or moved). Scripts are in
`experiments/`; their outputs are in `experiments/output/`. Each statement is tagged:

* **[measured]**: computed from the video by a script in this repository, with the result file named.
* **[observed]**: seen by eye in the extracted frames (`output/frames/contact_sheet.jpg`, `output/annot/`).
* **[assumption]**: not measurable from this video.

## Experiment 1 — video inspection (`exp1_video_inspection.py` → `output/exp1/`)

| Property | Value | Tag |
|---|---|---|
| Container / codec | MP4, H.264 video, AAC audio | measured (ffprobe) |
| Resolution | 848 × 478 | measured |
| Frames | 300 reported, 300 decoded, 0 decode errors | measured |
| FPS | 30.43 reported; 30.43 measured from timestamps (Δt 32.77–32.97 ms, so effectively constant frame rate) | measured |
| Duration | 9.858 s | measured |
| Lighting | mean luma 130.8, std over time 1.25 (steady indoor light, no flicker) | measured |
| Sharpness | Laplacian variance median 1083 (lower half of frame 934, p10 613); no strongly blurred frames | measured |
| Camera motion | hand-held or bumped: frame-to-frame background shift median 0.93 px, max 7.1 px; cumulative drift relative to frame 0 up to ~25 px (phase correlation and ECC agree within ~0.1 px) | measured |
| Camera angle | table height, looking horizontally across the desk at a striped curtain; the desk surface is seen edge-on | observed |
| Hand visibility | a fist and forearm, seen side-on, in every frame. MediaPipe Hand Landmarker found a hand in **3 / 300** frames | observed / measured |
| Pen visibility | a transparent pen; its **upper (non-writing) end** and part of the barrel protrude above the fist | observed |
| Pen-tip visibility | **the writing tip is never visible** (hidden below the fist / table edge) | observed |
| Writing surface visible | **no**; the paper is below the camera's line of sight | observed |
| Written text visible | **no** | observed |
| Audio | steady low-frequency noise with a few transients (~2.0, 3.8, 5.0, 8.4 s); no sustained pen-on-paper sound (`output/audio/spectrogram.png`) | measured / observed |

Plain background subtraction is not viable: the temporal median background is smeared by the camera drift
(`output/frames/bg_median.png`).

## Experiments 2 and 3 — pen detection and tip estimation (`exp2_3_pen_detection_eval.py` → `output/exp2_3/`)

**Ground truth.** I annotated the visible upper end of the pen by eye in 16 frames, every 20 frames from 0 to 280
plus frame 299 (`experiments/ground_truth_pen_top.json`). The estimated annotation uncertainty is about ±4 px.
Sixteen frames is a small sample, so the numbers below describe this clip only.

| Method | Frames with estimate | Median error (px) | Max error (px) | Annotated frames off by > 25 px |
|---|---|---|---|---|
| A. Colour threshold (bright, low saturation) | 300 / 300 | 294.7 | 512.1 | 14 / 16 |
| B. Texture detector, each frame independently | 300 / 300 | 7.55 | 325.3 | 4 / 16 |
| **C. Final tracker** (detector + camera compensation + tracklet selection + Kalman/RTS) | **300 / 300** (296 detected, 4 bridged) | **6.83** | **14.78** | **0 / 16** |
| D. OpenCV CSRT, initialised on ground truth | 300 / 300 | 6.85 | 22.8 | 0 / 16 |
| E. Lucas–Kanade flow, initialised on ground truth | 300 / 300 | 18.2 | 52.7 | 6 / 16 |
| F. MediaPipe index fingertip as a proxy | 3 / 300 | n/a | n/a | 16 / 16 (no estimate) |

All values are measured. Method B fails in frames 0–60, where it locks onto a long cupboard edge; method C fixes
this by preferring the tracklet that moves. CSRT and LK were given the ground-truth position in frame 0, which the
real pipeline does not have, so their rows are optimistic.

On a synthetic rendered video (known ground truth, `tests/synthetic.py`), the detector has a median error of
1.25 px and a max of 1.36 px, and produces no detections in frames where the pen is hidden [measured,
`tests/test_pen_tracking.py`].

## Experiment 4 — trajectory extraction (`exp4_7_pipeline_on_test_video.py` → `output/pipeline_test_video/`)

* `trajectory.csv` / `trajectory.json`: one row per frame with timestamp, status (`detected`/`predicted`/`lost`),
  confidence, raw image coordinates, camera-stabilised coordinates, normalised and smoothed coordinates, speed,
  acceleration, direction, curvature, pen orientation, camera shift, segment id and `pen_state="unknown"`.
* 296 detected, 4 predicted, 0 lost. The longest gap is under 5 frames, and no point was silently dropped.
  Median detection confidence 0.793 [measured].
* Extent of the stabilised path: 81.5 × 68.0 px. Path length 916.7 px over 9.86 s [measured].
* Shape: the point drifts left to right (≈335 → 408 px over about 8 s, then back) with 2–3 Hz vertical oscillations
  [measured: `plots/time_series.png`, `plots/reconstruction.png`].

## Experiment 5 — signal processing (`exp5_signal_processing.py` → `output/exp5/`)

Jitter is the median absolute second difference of position.

| Filter | Median error vs. GT (px) | Jitter (px) |
|---|---|---|
| none (tracker output) | 6.83 | 5.66 |
| moving average, 5 frames | 5.24 | 1.31 |
| One-Euro (min cutoff 1.5, β 0.02) | 5.83 | 1.63 |
| One-Euro (3, 0.05) | 4.91 | 2.46 |
| Savitzky–Golay 130 ms | 5.75 | 3.18 |
| **Savitzky–Golay 230 ms (kept)** | **4.86** | 2.10 |
| Savitzky–Golay 330 ms | 5.54 | 1.19 |
| Kalman + RTS | 4.94 | 1.50 |

All values are measured. Cross-correlation lag against the raw track is about 0 frames for every filter. The
differences between filters are within the ±4 px annotation uncertainty, so this experiment cannot pick a clear
winner. SG 230 ms is kept because it also gives clean derivatives.

The measured noise-floor speed is 43.8 px/s, against a median speed of 47.8 px/s. **Much of the measured "motion"
is at the noise level.** This limits how much the speed signal can be trusted for fine segmentation.

## Experiment 6 — plots

These are in `output/pipeline_test_video/plots/`:

* `trajectory_raw_vs_smoothed.png`
* `time_series.png`: x, y, speed, acceleration, confidence and camera shift, with pauses and gaps shaded.
* `direction_rose.png`
* `track_overlay_last_frame.jpg`

Also `output/exp2_3/tracker_vs_gt.jpg` and `output/exp5/filter_comparison.png`.

## Experiment 7 — reconstruction

`output/pipeline_test_video/plots/reconstruction.png` draws the stabilised path coloured by time, dashed where
bridged. It is captioned **"NOT the written text"**, because the tracked point is the pen's upper end.

---

## Answers to the feasibility questions

**1. Can the pen tip be detected reliably?**
No. The writing tip is not in the image in any frame [observed]. What can be detected reliably is the pen's
**visible upper end**: an estimate in 300/300 frames, with a median error of 6.8 px and a max of 14.8 px on
16 annotated frames [measured].

**2. What percentage of usable frames contain a valid pen-tip estimate?**
0 % for the writing tip. For the tracked upper end, 100 % of frames have an estimate: 98.7 % detected and 1.3 %
bridged by prediction [measured]. Accuracy was checked only on the 16 annotated frames.

**3. How often is the tip occluded?**
The writing tip is out of view or occluded in 100 % of frames [observed]. The upper end was never lost for more
than 4 frames [measured].

**4. Is the camera angle suitable?**
No. A horizontal view at table height hides the paper and the tip, so it cannot observe either the written path
or pen contact [observed].

**5. Can a usable 2-D trajectory be reconstructed?**
A trajectory of the pen's upper end can be reconstructed: complete, camera-stabilised and smoothed [measured]. It
is **not** the handwriting trajectory. The upper end also moves when the wrist and fingers rotate the pen, and its
amplitude (≈80 × 70 px) is comparable to the noise floor in speed terms [measured].

**6. Can movement pauses be identified?**
Partly. The segmenter finds 10 pauses and 10 movement segments, using speed hysteresis above the measured noise
floor [measured]. Because median speed is close to the noise floor, short or slow-movement pauses are uncertain.
Whether they correspond to letter or word boundaries cannot be checked without ground truth [assumption].

**7. Can possible stroke boundaries be estimated?**
Only as *candidates*: 32 candidate boundaries from pauses and velocity minima [measured]. True stroke boundaries
need pen-up/pen-down, which is not observable. `pen_state` is reported as `unknown` [observed: no contact view,
no usable audio].

**8. What information is missing?**
* The writing-tip position.
* Pen-on-paper contact (pen-up/pen-down).
* The 3-D pen pose, needed to map the upper end to the tip.
* The paper plane's orientation relative to the camera.
* Any label of what was written. No transcript exists, so no recognition accuracy can be computed.

**9. What additional recording conditions are necessary?**
* A camera above or in front of the writing area, so the **tip is visible** for most of the time. A top-down or
  steep view from the opposite side of the writing hand works best.
* A fixed camera (tripod), or keep a textured static background in view for stabilisation.
* At least 30 fps, preferably 60 fps, with a short exposure (bright light) to avoid motion blur.
* A pen with a distinctive tip (contrasting colour or marker band).
* To observe contact, one of:
  * a low side view at paper level;
  * a contact microphone;
  * a pressure-sensitive pen.
* A **transcript** of what was written for every recording, so paired data can be built (`video_dataset.py`) and
  CER/WER can be measured.

If the paper is in view, the written ink must still not be used. The system uses only the tip trajectory.

**10. Can the current video support actual handwriting recognition?**
**No.** The writing tip and the paper are never visible, so the video contains no direct measurement of the
written path. The backend therefore returns `recognition.status = "not_applicable"`, with the reason, and no
predicted text. Any text produced from this clip would be fabricated.
