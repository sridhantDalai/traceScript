# Research notes — recognising handwriting from pen movement in video

This document records the approaches considered, the sources they come from, what was chosen and why,
and what is expected to limit the system. **No accuracy figures from the literature are quoted**: published
numbers depend on datasets and protocols that do not match this project, and repeating them here would
suggest a level of performance this system has not shown. All numbers that do appear in this repository
were measured here and are reported in `EXPERIMENT_REPORT.md` and `FINAL_REPORT.md`.

## 1. Problem framing

| Setting | Input | Relation to this project |
|---|---|---|
| **Offline** handwriting recognition | an image of finished ink | Explicitly **excluded**: the paper/ink must not be used as the recognition signal. |
| **Online** handwriting recognition | time-ordered pen-tip samples `(x, y, t, pen-down)` from a tablet or stylus | The target representation. A video system succeeds only to the extent that it can produce this signal. |
| **Air-writing** recognition | 3-D/2-D trajectory of a finger or marker writing in the air, no pen-up information | Closest analogue for a video-derived trajectory: the signal is continuous, noisy and lacks pen-up/pen-down. |
| **Pen-trajectory recognition** | a trajectory of *some point on the pen* | Only equivalent to online recognition if the tracked point is the writing tip (or rigidly and predictably related to it). |
| **Video-based handwriting reconstruction** | camera video of a pen writing | Recover the tip path from video, then treat it as online handwriting. Early work: Munich & Perona; Bunke et al. |

The key observation: **online recognisers consume the tip trajectory**. Anything the camera cannot recover about
the tip (its position when occluded, and whether it touches the paper) is lost information that no model
downstream can invent.

## 2. Computer vision

### 2.1 Candidates and their fit to the actual footage

The test video (`testing/1.mp4`; details in `EXPERIMENT_REPORT.md`) is filmed at table height, looking
horizontally across the desk at a curtain. The paper and the writing tip are **not visible**. A transparent pen's
upper end, the fist and the forearm are visible. That determined which techniques were useful:

| Technique | Source | Used? | Why |
|---|---|---|---|
| Colour/threshold segmentation | standard OpenCV | Baseline only | The pen is transparent and the background has bright stripes; a colour threshold picks the background (measured: experiment 2, method A). |
| Texture ("smooth barrel") segmentation: low local std ∧ low saturation ∧ high value ∧ not skin, then PCA of elongated components | designed here, from standard morphology/PCA | **Yes** (`pen_detector.py`) | The transparent barrel blurs the textured background behind it, which is the most stable cue in this footage. |
| YCrCb skin segmentation | common colour-space skin model | **Yes** (hand-contact and occlusion reasoning) | Used to decide that a pen segment touches the hand and to explain gaps along the pen axis that the fist covers. |
| MediaPipe Hand Landmarker | Zhang et al. 2020 (MediaPipe Hands) | Optional ROI prior only | Hand landmarks are *hand* coordinates, not pen-tip coordinates. On the test video the hand was found in 3 of 300 frames (a fist seen side-on), so the backend probes the first 30 frames and disables the prior when it rarely fires. |
| Lucas–Kanade optical flow | Lucas & Kanade 1981 | Evaluated, not used | Drifts on the low-texture transparent pen (experiment 3, method E). |
| CSRT correlation tracker | Lukežič et al. 2017 (CSR-DCF) | Evaluated, not used | Similar median accuracy to the final tracker when initialised on ground truth, larger worst case, and it needs a manual initialisation. |
| Background subtraction (MOG2/median) | standard | Rejected | The camera moves (up to ~25 px), so a static background model smears. |
| Phase correlation for camera motion | Kuglin & Hines 1975 | **Yes** (`camera_motion.py`) | The background band (curtain) gives a reliable global shift; results agree with ECC to ~0.1 px on this video. |
| Kalman filter + RTS smoother | Kalman 1960; Rauch, Tung & Striebel 1965 | **Yes** (`pen_tracker.py`) | Constant-velocity model, χ² gating to reject outliers, bridging of short gaps only (≤ 5 frames, flagged `predicted`); longer gaps are `lost` with no coordinates. |
| Savitzky–Golay smoothing/differentiation | Savitzky & Golay 1964 | **Yes** (`signal_processing.py`) | Smooths while preserving peaks, gives derivatives directly. Gap-aware; resamples variable-frame-rate data to a uniform grid. |
| One-Euro filter | Casiez, Roussel & Vogel 2012 | Implemented, compared | Good for low-lag interactive use; offline analysis can use the non-causal SG/RTS instead (experiment 5). |

### 2.2 Tip localisation

If the writing tip is visible, its image position is the measurement. If only the upper end is visible
(this video), the upper end is a **different point**: it moves with the tip but also rotates about the grip
(wrist and finger rotation), so its path is a distorted, partly unrelated version of the written path. The backend
records which point was tracked (`tracked_point: pen_tip | pen_upper_end`) and refuses to run recognition when it
was not the tip. Estimating the tip from the upper end would require the 3-D pen pose and the pen length, which a
single side-on camera does not give reliably.

### 2.3 Pen-up/pen-down

Online recognisers rely on pen-up/pen-down. A camera can only estimate contact if it sees the tip relative to the
paper (e.g. a side view at paper level with the tip visible, or the tip's shadow), or with additional sensing
(audio of the pen on paper, a pressure sensor). In the test video the contact point is out of view and the audio
has no sustained writing sound (experiment 1), so `pen_state` is always reported as `unknown`.

## 3. Sequence recognition

| Approach | Sources | Notes |
|---|---|---|
| HMM-based online recognition | surveyed in Plamondon & Srihari 2000 | Classic; needs per-character models and careful feature engineering. |
| (Bi)LSTM + CTC | Graves et al. 2006 (CTC); Graves et al. 2009 (BLSTM-CTC for handwriting) | Alignment-free training on unsegmented sequences; well established for online handwriting. |
| GRU instead of LSTM | Cho et al. 2014 | Similar behaviour; no reason to prefer it at this scale. |
| Conv front-end + BiLSTM + CTC | Carbune et al. 2020 (Google's online handwriting recogniser) | Production-scale evidence that this family works for online ink when large labelled data exist. |
| Transformer encoders/seq2seq | Vaswani et al. 2017 | Typically need far more labelled data; no advantage expected with the data available here. |
| Language-model-assisted decoding | prefix beam search (Hannun et al. 2014); lexicon constraints | Helps when visual evidence is strong. It must stay **separate from the evidence**, otherwise the LM can produce fluent text from noise. |

**Chosen:** a small conv front-end (stride 2) + 2-layer BiLSTM + CTC (`app/core/recognition.py`, ~0.62 M
parameters). Input features are arc-length-resampled `dx, dy, cos θ, sin θ, turning angle, pen-state, log speed`
(`feature_extraction.py`). Decoding is CTC greedy and prefix beam search on the model's own probabilities; an
optional lexicon is scored separately with the exact CTC likelihood and reported as a separate ranked list, never
merged into the predicted text.

### Validation against available data

A recogniser needs labelled `(tip trajectory, text)` pairs. Of the data available:

* **The test video** is a single unlabelled clip in which the tip is not observed. It cannot be used for training or
  evaluation, and nothing trained on it would generalise.
* **UCI Character Trajectories** (Williams, Toussaint & Storkey; UCI ML Repository): 2858 single-character pen-tip
  trajectories, 20 lowercase letters (`a b c d e g h l m n o p q r s u v w y z`), **one writer**, tablet-captured.
  The repository downloads it and uses it (`app/datasets/uci_character_trajectories.py`).
* **IAM-OnDB** (Liwicki & Bunke 2005) and **UNIPEN** (Guyon et al. 1994) are standard multi-writer online
  datasets but require registration/licence acceptance, so they were not downloaded automatically.

Training is done on words *synthesised* by concatenating UCI character trajectories with pen-up transits,
slant/scale augmentation, resampling to 30 Hz, positional noise and, in 60 % of examples, pen-state hidden (as it
would be from video). This is a **proxy benchmark**: one writer, 20 letters, synthetic joins. It shows whether the
architecture and feature pipeline work; it says nothing about recognition of real video-derived trajectories.

To learn from real video, `app/datasets/video_dataset.py` defines a paired format (`video + transcript`,
`manifest.jsonl`) and `scripts/dataset_add_sample.py` / `scripts/evaluate_video_dataset.py` add and evaluate
samples; the evaluator refuses to report accuracy when it has no labelled samples.

## 4. Expected limitations

1. With the tip hidden, there is no recognisable handwriting signal. The system reports trajectory analytics only.
2. Even with the tip visible, a single camera gives a 2-D projection; perspective and foreshortening distort shapes
   unless the camera looks roughly perpendicular to the paper.
3. Without pen-up/pen-down, letters joined by in-air movements are harder to segment; air-writing literature
   (e.g. Chen, AlRegib & Juang 2016) treats this as a harder problem than tablet input.
4. 30 fps sampling under-resolves fast strokes compared with 100–200 Hz tablets.
5. A single-writer, 20-letter training set cannot cover general handwriting.

## 5. Experimental conclusions (summary; details in `EXPERIMENT_REPORT.md`)

* The visible upper end of the pen can be tracked in every frame of the test video (296 detected, 4 bridged)
  with a median error of 6.8 px against 16 hand-annotated frames.
* That point is not the writing tip, so the trajectory is not the written text, and recognition is correctly refused.
* Texture-based detection, camera-motion compensation, Kalman/RTS and Savitzky–Golay are adequate for this footage;
  colour thresholds, LK flow and MediaPipe landmarks are not.

## References

* Bunke, H., von Siebenthal, T., Yamasaki, T., Schenkel, M. (1999). *Online handwriting data acquisition using a video camera.* ICDAR.
* Carbune, V. et al. (2020). *Fast multi-language LSTM-based online handwriting recognition.* IJDAR 23.
* Casiez, G., Roussel, N., Vogel, D. (2012). *1€ Filter: a simple speed-based low-pass filter for noisy input in interactive systems.* CHI.
* Chen, M., AlRegib, G., Juang, B.-H. (2016). *Air-Writing Recognition — Part I/II.* IEEE Trans. Human-Machine Systems 46(3).
* Cho, K. et al. (2014). *Learning phrase representations using RNN encoder–decoder for statistical machine translation.* EMNLP.
* Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). *Connectionist temporal classification.* ICML.
* Graves, A. et al. (2009). *A novel connectionist system for unconstrained handwriting recognition.* IEEE TPAMI 31(5).
* Guyon, I. et al. (1994). *UNIPEN project of on-line data exchange and recognizer benchmarks.* ICPR.
* Hannun, A. et al. (2014). *First-pass large vocabulary continuous speech recognition using bi-directional recurrent DNNs.* arXiv:1408.2873.
* Kalman, R. E. (1960). *A new approach to linear filtering and prediction problems.* J. Basic Engineering.
* Kuglin, C. D., Hines, D. C. (1975). *The phase correlation image alignment method.* IEEE Conf. Cybernetics and Society.
* Liwicki, M., Bunke, H. (2005). *IAM-OnDB — an on-line English sentence database acquired from handwritten text on a whiteboard.* ICDAR.
* Lucas, B. D., Kanade, T. (1981). *An iterative image registration technique with an application to stereo vision.* IJCAI.
* Lukežič, A. et al. (2017). *Discriminative correlation filter with channel and spatial reliability.* CVPR.
* Munich, M. E., Perona, P. (2002). *Visual input for pen-based computers.* IEEE TPAMI 24(3).
* Plamondon, R., Srihari, S. N. (2000). *On-line and off-line handwriting recognition: a comprehensive survey.* IEEE TPAMI 22(1).
* Rauch, H. E., Tung, F., Striebel, C. T. (1965). *Maximum likelihood estimates of linear dynamic systems.* AIAA Journal 3(8).
* Savitzky, A., Golay, M. J. E. (1964). *Smoothing and differentiation of data by simplified least squares procedures.* Analytical Chemistry 36(8).
* Vaswani, A. et al. (2017). *Attention is all you need.* NeurIPS.
* Williams, B. H., Toussaint, M., Storkey, A. J. — *Character Trajectories* data set, UCI Machine Learning Repository.
* Zhang, F. et al. (2020). *MediaPipe Hands: on-device real-time hand tracking.* arXiv:2006.10214.
